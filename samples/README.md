# MIRIX Samples

Small scripts that show how to use MIRIX from Python.

Most of them talk to a running MIRIX server through `MirixClient`, so start the server first
from the repository root:

```bash
python scripts/start_server.py --reload
```

| Script | What it shows |
| --- | --- |
| `run_client.py` | Connects to a server, sets up the meta agent, then adds, retrieves and searches memories. |
| `new_client_example.py` | The `MirixClient` calls `add`, `retrieve_with_conversation`, `retrieve_with_topic` and `search`. |
| `add_test_memory.py` | Adds memories of several types (core, episodic, procedural, semantic). |
| `mirix_memory_viewer.py` | Retrieves the memories of one user and prints them by memory type. |
| `load_json_batch_conversations.py` | Loads conversations from a JSON file in batches (`--batch-size`, `--delay`, `--dry-run`). |
| `load_test_add_memory.py` | Load test that adds messages from `load_test_messages.txt`. |
| `generate_demo_api_key.py` | Creates the demo organization and client if they do not exist and prints a new API key. |
| `custom_auth_example.py` | Registers a custom authentication provider for LLM endpoints that need short-lived tokens. |
| `langgraph_integration.py` | LangGraph chatbot (Gemini) with memory through `MirixClient`. |
| `langgraph_integration_azure.py` | LangGraph chatbot with memory through the `Mirix` SDK class and an Azure OpenAI key. |
| `claude_agent.py` | Claude Agent SDK agent with MIRIX memory added to its system prompt. |
| `claude_agent_original.py` | The same Claude Agent SDK agent without MIRIX, for comparison with `claude_agent.py`. |
