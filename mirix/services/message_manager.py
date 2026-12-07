from datetime import datetime
from typing import Dict, List, Optional

from sqlalchemy import select

from mirix.orm.errors import NoResultFound
from mirix.orm.message import Message as MessageModel
from mirix.schemas.client import Client as PydanticClient
from mirix.schemas.enums import MessageRole
from mirix.schemas.message import Message as PydanticMessage
from mirix.schemas.message import MessageUpdate
from mirix.services.image_store import (
    message_image_ids,
    release_message_images,
    unlink_image_paths,
)
from mirix.services.utils import update_timezone
from mirix.utils import enforce_types


class MessageManager:
    """Manager class to handle business logic related to Messages."""

    def __init__(self):
        from mirix.server.server import db_context

        self.session_maker = db_context

    @update_timezone
    @enforce_types
    async def get_message_by_id(
        self, message_id: str, actor: PydanticClient, use_cache: bool = True
    ) -> Optional[PydanticMessage]:
        """Fetch a message by ID (with cache - Redis or a custom cache provider)."""
        from mirix.log import get_logger

        logger = get_logger(__name__)
        cache_provider = None
        try:
            from mirix.database.cache_provider import get_cache_provider

            cache_provider = get_cache_provider()

            if use_cache and cache_provider:
                cache_key = f"{cache_provider.MESSAGE_PREFIX}{message_id}"
                cached_data = await cache_provider.get_hash(cache_key)
                if cached_data:
                    return PydanticMessage(**cached_data)
        except Exception as e:
            logger.warning("Cache read failed for message %s: %s", message_id, e)

        # Cache MISS or no cache - fetch from PostgreSQL
        async with self.session_maker() as session:
            try:
                message = await MessageModel.read(db_session=session, identifier=message_id, actor=actor)
                pydantic_message = message.to_pydantic()

                try:
                    if cache_provider:
                        from mirix.settings import settings

                        cache_key = f"{cache_provider.MESSAGE_PREFIX}{message_id}"
                        data = pydantic_message.model_dump(mode="json")
                        await cache_provider.set_hash(cache_key, data, ttl=settings.redis_ttl_messages)
                except Exception as e:
                    logger.warning("Failed to populate cache for message %s: %s", message_id, e)

                return pydantic_message
            except NoResultFound:
                return None

    @update_timezone
    @enforce_types
    async def get_messages_by_ids(
        self, message_ids: List[str], actor: PydanticClient, use_cache: bool = True
    ) -> List[PydanticMessage]:
        """Fetch messages by ID and return them in the requested order."""
        # TODO: Add Redis pipeline support for batch retrieval when use_cache=True
        async with self.session_maker() as session:
            results = await MessageModel.list(
                db_session=session,
                id=message_ids,
                organization_id=actor.organization_id,
                limit=len(message_ids),
            )

            # Return messages in requested order, skipping any missing IDs
            # (messages may be missing due to concurrent summarization/cleanup by other workers)
            result_dict = {msg.id: msg.to_pydantic() for msg in results}
            return [result_dict[msg_id] for msg_id in message_ids if msg_id in result_dict]

    @enforce_types
    async def create_message(
        self,
        pydantic_msg: PydanticMessage,
        actor: PydanticClient,
        use_cache: bool = True,
        client_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> PydanticMessage:
        """Create a new message (with Redis Hash caching).

        Args:
            pydantic_msg: The message data to create
            actor: Client performing the operation (for audit trail)
            use_cache: If True, cache in Redis. If False, skip caching.
            client_id: Optional client_id for data scoping (defaults to actor.id)
            user_id: Optional user_id for data scoping (defaults to None)
        """
        async with self.session_maker() as session:
            # Set the organization id of the Pydantic message
            pydantic_msg.organization_id = actor.organization_id

            # Set client_id: use provided value, or from message, or from actor
            if client_id:
                pydantic_msg.client_id = client_id
            elif not pydantic_msg.client_id:
                pydantic_msg.client_id = actor.id

            # Set user_id: use provided value, or from message, or fallback to default user
            if user_id is not None:
                pydantic_msg.user_id = user_id
            elif not pydantic_msg.user_id:
                # Fallback: use default system user for client-level operations
                from mirix.services.user_manager import UserManager

                pydantic_msg.user_id = UserManager.ADMIN_USER_ID

            msg_data = pydantic_msg.model_dump()
            msg = MessageModel(**msg_data)
            await msg.create_with_redis(session, actor=actor, use_cache=use_cache)
            return msg.to_pydantic()

    @enforce_types
    async def create_many_messages(
        self,
        pydantic_msgs: List[PydanticMessage],
        actor: PydanticClient,
        client_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> List[PydanticMessage]:
        """Create multiple messages."""
        return [
            await self.create_message(m, actor=actor, client_id=client_id, user_id=user_id)
            for m in pydantic_msgs
        ]

    @enforce_types
    async def update_message_by_id(
        self, message_id: str, message_update: MessageUpdate, actor: PydanticClient
    ) -> PydanticMessage:
        """
        Updates an existing record in the database with values from the provided record object.
        """
        async with self.session_maker() as session:
            # Fetch existing message from database
            message = await MessageModel.read(
                db_session=session,
                identifier=message_id,
                actor=actor,
            )

            # Some safety checks specific to messages
            if message_update.tool_calls and message.role != MessageRole.assistant:
                raise ValueError(
                    f"Tool calls {message_update.tool_calls} can only be added to assistant messages. Message {message_id} has role {message.role}."
                )
            if message_update.tool_call_id and message.role != MessageRole.tool:
                raise ValueError(
                    f"Tool call IDs {message_update.tool_call_id} can only be added to tool messages. Message {message_id} has role {message.role}."
                )

            # get update dictionary
            update_data = message_update.model_dump(exclude_unset=True, exclude_none=True)
            # Remove redundant update fields
            update_data = {key: value for key, value in update_data.items() if getattr(message, key) != value}

            for key, value in update_data.items():
                setattr(message, key, value)
            await message.update_with_redis(db_session=session, actor=actor)  # Update PostgreSQL + Redis

            return message.to_pydantic()

    @enforce_types
    async def delete_message_by_id(self, message_id: str, actor: PydanticClient) -> bool:
        """Delete a message (removes from cache)."""
        async with self.session_maker() as session:
            try:
                msg = await MessageModel.read(
                    db_session=session,
                    identifier=message_id,
                    actor=actor,
                )
                # Remove from cache before hard delete
                from mirix.database.cache_provider import get_cache_provider

                cache_provider = get_cache_provider()
                if cache_provider:
                    cache_key = f"{cache_provider.MESSAGE_PREFIX}{message_id}"
                    await cache_provider.delete(cache_key)
                image_ids = message_image_ids([msg.content])
                await msg.hard_delete(session, actor=actor)
            except NoResultFound:
                raise ValueError(f"Message with id {message_id} not found.")
            released = await release_message_images(session, file_ids=image_ids)
            await session.commit()
        await unlink_image_paths(released, session_maker=self.session_maker)

    @enforce_types
    async def delete_by_client_id(self, actor: PydanticClient) -> int:
        """
        Bulk delete all NON-SYSTEM messages for a client (removes from Redis cache).
        System messages are preserved as they are essential for agent functionality.
        Optimized with single DB query and batch Redis deletion.

        Args:
            actor: Client whose messages to delete (uses actor.id as client_id)

        Returns:
            Number of records deleted
        """
        from mirix.database.redis_client import get_redis_client
        from mirix.schemas.message import MessageRole

        async with self.session_maker() as session:
            # Get IDs for non-system messages only (preserve system messages)
            stmt = select(MessageModel.id, MessageModel.content).where(
                MessageModel.client_id == actor.id,
                MessageModel.role != MessageRole.system,
            )
            result = await session.execute(stmt)
            fetched = result.all()
            message_ids = [row[0] for row in fetched]

            count = len(message_ids)
            if count == 0:
                return 0

            # Bulk delete in single query (exclude system messages)
            from sqlalchemy import delete

            await session.execute(
                delete(MessageModel).where(
                    MessageModel.client_id == actor.id,
                    MessageModel.role != MessageRole.system,
                )
            )
            # The images these messages carried (the meta agent's copies of
            # conversation images) go with them unless another message still
            # references them.
            released = await release_message_images(
                session, file_ids=message_image_ids(row[1] for row in fetched)
            )
            await session.commit()
        await unlink_image_paths(released, session_maker=self.session_maker)

        # Batch delete from Redis cache (outside of session context)
        redis_client = get_redis_client()
        if redis_client and message_ids:
            redis_keys = [f"{redis_client.MESSAGE_PREFIX}{msg_id}" for msg_id in message_ids]

            # Delete in batches to avoid command size limits
            BATCH_SIZE = 1000
            for i in range(0, len(redis_keys), BATCH_SIZE):
                batch = redis_keys[i : i + BATCH_SIZE]
                await redis_client.client.delete(*batch)

        return count

    async def soft_delete_by_client_id(self, actor: PydanticClient) -> int:
        """
        Bulk soft delete all messages for a client (updates Redis cache).

        Args:
            actor: Client whose messages to soft delete (uses actor.id as client_id)

        Returns:
            Number of records soft deleted
        """
        from mirix.database.redis_client import get_redis_client

        async with self.session_maker() as session:
            # Query all non-deleted records for this client (use actor.id)
            stmt = select(MessageModel).where(
                MessageModel.client_id == actor.id,
                MessageModel.is_deleted == False,
            )
            result = await session.execute(stmt)
            messages = result.scalars().all()

            count = len(messages)
            if count == 0:
                return 0

            # Extract IDs BEFORE committing (to avoid detached instance errors)
            message_ids = [msg.id for msg in messages]

            # Soft delete from database (set is_deleted = True directly, don't call msg.delete())
            for msg in messages:
                msg.is_deleted = True
                msg.set_updated_at()

            await session.commit()

        # Update Redis cache with is_deleted=true (outside session)
        redis_client = get_redis_client()
        if redis_client:
            for msg_id in message_ids:
                redis_key = f"{redis_client.MESSAGE_PREFIX}{msg_id}"
                try:
                    await redis_client.client.hset(redis_key, "is_deleted", "true")
                except Exception:
                    # If update fails, remove from cache
                    await redis_client.delete(redis_key)

        return count

    async def soft_delete_by_user_id(self, user_id: str) -> int:
        """
        Bulk soft delete all messages for a user (updates Redis cache).

        Args:
            user_id: ID of the user whose messages to soft delete

        Returns:
            Number of records soft deleted
        """
        from mirix.database.redis_client import get_redis_client

        async with self.session_maker() as session:
            # Query all non-deleted records for this user
            stmt = select(MessageModel).where(
                MessageModel.user_id == user_id,
                MessageModel.is_deleted == False,
            )
            result = await session.execute(stmt)
            messages = result.scalars().all()

            count = len(messages)
            if count == 0:
                return 0

            # Extract IDs BEFORE committing (to avoid detached instance errors)
            message_ids = [msg.id for msg in messages]

            # Soft delete from database (set is_deleted = True directly, don't call msg.delete())
            for msg in messages:
                msg.is_deleted = True
                msg.set_updated_at()

            await session.commit()

        # Update Redis cache with is_deleted=true (outside session)
        redis_client = get_redis_client()
        if redis_client:
            for msg_id in message_ids:
                redis_key = f"{redis_client.MESSAGE_PREFIX}{msg_id}"
                try:
                    await redis_client.client.hset(redis_key, "is_deleted", "true")
                except Exception:
                    # If update fails, remove from cache
                    await redis_client.delete(redis_key)

        return count

    async def delete_by_user_id(self, user_id: str) -> int:
        """
        Bulk hard delete all NON-SYSTEM messages for a user (removes from Redis cache).
        System messages are preserved as they are essential for agent functionality.
        Optimized with single DB query and batch Redis deletion.

        Args:
            user_id: ID of the user whose messages to delete

        Returns:
            Number of records deleted
        """
        from mirix.database.redis_client import get_redis_client
        from mirix.schemas.message import MessageRole
        from sqlalchemy import delete

        async with self.session_maker() as session:
            # Get IDs for non-system messages only (preserve system messages)
            stmt = select(MessageModel.id, MessageModel.content).where(
                MessageModel.user_id == user_id,
                MessageModel.role != MessageRole.system,
            )
            result = await session.execute(stmt)
            fetched = result.all()
            message_ids = [row[0] for row in fetched]

            count = len(message_ids)
            if count == 0:
                return 0

            # Bulk delete in single query (exclude system messages)
            await session.execute(
                delete(MessageModel).where(
                    MessageModel.user_id == user_id,
                    MessageModel.role != MessageRole.system,
                )
            )
            # Their images too — including legacy files rows that carry no
            # user_id — unless another message still references them.
            released = await release_message_images(
                session, file_ids=message_image_ids(row[1] for row in fetched)
            )
            await session.commit()
        await unlink_image_paths(released, session_maker=self.session_maker)

        # Batch delete from Redis cache (outside of session context)
        redis_client = get_redis_client()
        if redis_client and message_ids:
            redis_keys = [f"{redis_client.MESSAGE_PREFIX}{msg_id}" for msg_id in message_ids]

            # Delete in batches to avoid command size limits
            BATCH_SIZE = 1000
            for i in range(0, len(redis_keys), BATCH_SIZE):
                batch = redis_keys[i : i + BATCH_SIZE]
                await redis_client.client.delete(*batch)

        return count

    @enforce_types
    async def size(
        self,
        actor: PydanticClient,
        role: Optional[MessageRole] = None,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> int:
        """Get the total count of messages with optional filters.

        Args:
            actor: The client requesting the count
            role: The role of the message
        """
        async with self.session_maker() as session:
            return await MessageModel.size(
                db_session=session,
                actor=actor,
                role=role,
                user_id=user_id,
                agent_id=agent_id,
            )

    @update_timezone
    @enforce_types
    async def list_user_messages_for_agent(
        self,
        agent_id: str,
        actor: Optional[PydanticClient] = None,
        cursor: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        limit: Optional[int] = 50,
        filters: Optional[Dict] = None,
        query_text: Optional[str] = None,
        ascending: bool = True,
        session_id: Optional[str] = None,
    ) -> List[PydanticMessage]:
        """List user messages with flexible filtering and pagination options.

        Args:
            cursor: Cursor-based pagination - return records after this ID (exclusive)
            start_date: Filter records created after this date
            end_date: Filter records created before this date
            limit: Maximum number of records to return
            filters: Additional filters to apply
            query_text: Optional text to search for in message content
            session_id: Optional session id to filter by (exact match on column).

        Returns:
            List[PydanticMessage] - List of messages matching the criteria
        """
        message_filters = {"role": "user"}
        if filters:
            message_filters.update(filters)

        return await self.list_messages_for_agent(
            agent_id=agent_id,
            actor=actor,
            cursor=cursor,
            start_date=start_date,
            end_date=end_date,
            limit=limit,
            filters=message_filters,
            query_text=query_text,
            ascending=ascending,
            session_id=session_id,
        )

    @update_timezone
    @enforce_types
    async def list_messages_for_agent(
        self,
        agent_id: str,
        actor: Optional[PydanticClient] = None,
        cursor: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        limit: Optional[int] = 50,
        filters: Optional[Dict] = None,
        query_text: Optional[str] = None,
        ascending: bool = True,
        use_cache: bool = True,
        session_id: Optional[str] = None,
    ) -> List[PydanticMessage]:
        """List messages with flexible filtering and pagination options.

        Args:
            cursor: Cursor-based pagination - return records after this ID (exclusive)
            start_date: Filter records created after this date
            end_date: Filter records created before this date
            limit: Maximum number of records to return
            filters: Additional filters to apply
            query_text: Optional text to search for in message content
            use_cache: Control Redis cache behavior (default: True)
                      Note: Currently this method only queries PostgreSQL.
                      Redis list retrieval for messages is not yet implemented.

        Returns:
            List[PydanticMessage] - List of messages matching the criteria
        """
        async with self.session_maker() as session:
            # Start with base filters
            message_filters = {"agent_id": agent_id}
            if actor:
                message_filters.update({"organization_id": actor.organization_id})
            if filters:
                message_filters.update(filters)
            if session_id is not None:
                message_filters["session_id"] = session_id

            results = await MessageModel.list(
                db_session=session,
                cursor=cursor,
                start_date=start_date,
                end_date=end_date,
                limit=limit,
                query_text=query_text,
                ascending=ascending,
                **message_filters,
            )

            return [msg.to_pydantic() for msg in results]

    @staticmethod
    def _select_retained_session_ids(
        session_first_seen: Dict[str, datetime],
        retain_last_n_sessions: int,
    ) -> set:
        """Select the most-recent N session_ids to retain (DB-free, pure logic).

        Args:
            session_first_seen: mapping of session_id -> MIN(created_at) for that
                session. session_id keys must be non-null (NULL session_ids are
                never part of any retained session and must be filtered out by the
                caller before building this mapping).
            retain_last_n_sessions: how many of the most-recent sessions to retain.
                <= 0 retains nothing.

        Returns:
            set of session_ids that should be retained (the N sessions whose first
            message is the most recent). Ordering is by MIN(created_at) DESC, with
            session_id as a deterministic tie-breaker so the window is stable.
        """
        if retain_last_n_sessions <= 0 or not session_first_seen:
            return set()
        # Sessions with a known first-seen timestamp: most-recent first, breaking
        # ties on session_id (desc) for determinism. Sessions whose timestamp is
        # None (no created_at on any row) are treated as OLDEST and ordered after
        # the timestamped ones — this also avoids ever comparing None to datetime.
        with_ts = sorted(
            (kv for kv in session_first_seen.items() if kv[1] is not None),
            key=lambda kv: (kv[1], kv[0]),
            reverse=True,
        )
        without_ts = sorted(
            (sid for sid, ts in session_first_seen.items() if ts is None),
            reverse=True,
        )
        ordered = [sid for sid, _ in with_ts] + list(without_ts)
        return set(ordered[:retain_last_n_sessions])

    @enforce_types
    async def delete_detached_messages_for_agent(
        self,
        agent_id: str,
        actor: PydanticClient,
        retain_last_n_sessions: int = 0,
        user_id: Optional[str] = None,
    ) -> int:
        """
        Delete messages that belong to an agent but are not in the agent's current message_ids list.

        This is useful for cleaning up messages that were removed from context during
        context window management but still exist in the database.

        Args:
            agent_id: The ID of the agent to clean up messages for
            actor: The user performing this action
            retain_last_n_sessions: When > 0, the raw messages of the most-recent N
                sessions (by MIN(created_at) per session, descending) are EXCLUDED
                from the hard-delete set even though they are detached from the
                agent's message_ids. This preserves a bounded rolling window of raw
                transcript so a later distiller / auto-dream pass can read it. The
                retained rows are NOT re-added to message_ids / in-context (token
                economy preserved). 0 (default) preserves the legacy behavior of
                deleting every detached message.
            user_id: Optional user scoping for the retained-session window. When
                provided (and retain_last_n_sessions > 0), the most-recent-N session
                set is computed per (agent, user) so one user's sessions never evict
                or count toward another user's retained window on a shared agent.

        Returns:
            int: Number of messages deleted
        """
        async with self.session_maker() as session:
            # First, get the agent to access its current message_ids
            from mirix.orm.agent import Agent as AgentModel

            try:
                agent = await AgentModel.read(db_session=session, identifier=agent_id, actor=actor)
            except NoResultFound:
                raise ValueError(f"Agent with id {agent_id} not found.")

            # Get current message_ids (messages that should be kept)
            current_message_ids = set(agent.message_ids or [])

            # Find all messages for this agent — a SINGLE snapshot used both to
            # compute the retained rolling window and to pick delete candidates,
            # so there is no read-read race between the two.
            all_messages = await MessageModel.list(
                db_session=session,
                agent_id=agent_id,
                organization_id=actor.organization_id,
                limit=None,  # Get all messages
            )

            # Compute the set of session_ids to retain (bounded rolling window).
            # When retention is active AND a user_id is given, BOTH the window and
            # the delete scope are restricted to that user, so one user's cleanup
            # can never evict or delete another user's retained sessions on a
            # shared agent.
            retained_session_ids: set = set()
            scope_to_user = retain_last_n_sessions > 0 and user_id is not None
            if retain_last_n_sessions > 0:
                # Per-session first-seen timestamp, computed in-memory from the
                # snapshot above (no second query). Mirrors agent_trigger_state's
                # MIN(created_at)-per-session windowing. A session whose rows all
                # lack created_at keeps a None timestamp and is treated as oldest.
                session_first_seen: Dict[str, Optional[datetime]] = {}
                for msg in all_messages:
                    sid = msg.session_id
                    if sid is None:
                        continue
                    if scope_to_user and msg.user_id != user_id:
                        continue
                    ts = msg.created_at
                    if sid not in session_first_seen:
                        session_first_seen[sid] = ts
                    else:
                        cur = session_first_seen[sid]
                        if cur is None:
                            session_first_seen[sid] = ts
                        elif ts is not None and ts < cur:
                            session_first_seen[sid] = ts
                retained_session_ids = self._select_retained_session_ids(
                    session_first_seen, retain_last_n_sessions
                )

            # Identify detached messages (not in current message_ids). Keep any
            # message whose session_id is in the retained rolling window, and —
            # when retention is user-scoped — only treat THIS user's messages as
            # delete candidates so other users' rows are never touched.
            detached_messages = [
                msg
                for msg in all_messages
                if msg.id not in current_message_ids
                and msg.session_id not in retained_session_ids
                and (not scope_to_user or msg.user_id == user_id)
            ]

            # Delete detached messages (and clean up Redis cache)
            deleted_count = 0
            from mirix.database.redis_client import get_redis_client

            redis_client = get_redis_client()

            image_ids = message_image_ids(msg.content for msg in detached_messages)
            for msg in detached_messages:
                # Remove from Redis cache
                if redis_client:
                    redis_key = f"{redis_client.MESSAGE_PREFIX}{msg.id}"
                    await redis_client.delete(redis_key)
                await msg.hard_delete(session, actor=actor)
                deleted_count += 1

            # The images only the deleted messages referenced (e.g. the meta
            # agent's copies of conversation images) go with them.
            released = await release_message_images(session, file_ids=image_ids)
            await session.commit()
        await unlink_image_paths(released, session_maker=self.session_maker)
        return deleted_count

    @enforce_types
    async def cleanup_all_detached_messages(self, actor: PydanticClient) -> Dict[str, int]:
        """
        Cleanup detached messages for all agents in the organization.

        WARNING: this is a destructive, organization-wide purge that does NOT honor
        the last-N-session retention window (it hard-deletes every detached message
        for every agent). Do NOT point it at the meta_memory_agent if you rely on the
        MESSAGE_RETAIN_LAST_N_SESSIONS rolling window for session distillation /
        auto-dream — use delete_detached_messages_for_agent(retain_last_n_sessions=...)
        for retention-aware cleanup. Kept as an explicit legacy full-purge helper.

        Args:
            actor: The user performing this action

        Returns:
            Dict[str, int]: Dictionary mapping agent_id to number of messages deleted
        """
        from mirix.orm.agent import Agent as AgentModel

        async with self.session_maker() as session:
            # Get all agents for this organization
            agents = await AgentModel.list(
                db_session=session, organization_id=actor.organization_id, limit=None
            )

            cleanup_results = {}
            total_deleted = 0
            image_ids: List[str] = []

            for agent in agents:
                # Get current message_ids for this agent
                current_message_ids = set(agent.message_ids or [])

                # Find all messages for this agent
                all_messages = await MessageModel.list(
                    db_session=session,
                    agent_id=agent.id,
                    organization_id=actor.organization_id,
                    limit=None,
                )

                # Identify and delete detached messages
                detached_messages = [msg for msg in all_messages if msg.id not in current_message_ids]

                deleted_count = 0
                from mirix.database.redis_client import get_redis_client

                redis_client = get_redis_client()

                image_ids.extend(
                    message_image_ids(msg.content for msg in detached_messages)
                )
                for msg in detached_messages:
                    # Remove from Redis cache
                    if redis_client:
                        redis_key = f"{redis_client.MESSAGE_PREFIX}{msg.id}"
                        await redis_client.delete(redis_key)
                    await msg.hard_delete(session)
                    deleted_count += 1

                cleanup_results[agent.id] = deleted_count
                total_deleted += deleted_count

            released = await release_message_images(session, file_ids=image_ids)
            await session.commit()
            cleanup_results["total"] = total_deleted
        await unlink_image_paths(released, session_maker=self.session_maker)
        return cleanup_results
