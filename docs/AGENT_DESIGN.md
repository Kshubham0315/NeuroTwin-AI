# NeuroTwin-AI Phase 1: Data Intelligence Agent Design

## 1. Overview

The **Data Intelligence Agent** (`agents/data_intelligence/`) is the first autonomous LangGraph agent in NeuroTwin-AI. It translates natural-language industrial data engineering requests into grounded tool calls, inspects real metadata before acting, diagnoses data quality issues, recommends safe preprocessing, and executes approved preparation workflows.

---

## 2. LangGraph Architecture (`agents/data_intelligence/graph.py`)

```
START ──▶ [agent_node (LLM + System Prompt + Bound Tools)]
                │
                ├── (AIMessage has tool_calls) ──▶ [logged_tools_node (ToolNode)] ──┐
                │                                                                    │
                └── (Final AIMessage, no tool_calls) ──▶ END                        │
                                                                                     │
                ◀────────────────────────────────────────────────────────────────────┘
```

- **State (`AgentState`):** Tracks `messages` (`add_messages`), `dataset_context`, `approval_granted`, `execution_log`, `tool_results`, and `errors`.
- **Execution Logging:** Every run appends a structured JSONL trace to `logs/agent_executions.jsonl` recording timestamp, query, provider/model, node transitions, invoked tools, and errors.

---

## 3. Tool Inventory (`agents/data_intelligence/tools.py`)

All 9 tools validate arguments via Pydantic schemas (`schemas.py`), return structured `ToolExecutionResult` JSON envelopes, catch errors gracefully, and never fabricate statistics:

1. `list_available_datasets()` — Lists configured datasets, local availability, status, dimensions, and license.
2. `inspect_dataset(dataset_name, subset)` — Inspects live shape, dtypes, missing counts, sample rows, and manifest metadata.
3. `get_dataset_metadata(dataset_name, subset)` — Reads/updates SHA-256 checksum, path, source, and record counts in `data/metadata/`.
4. `generate_eda_report(dataset_name, subset)` — Executes `EDAEngine` to generate JSON, Markdown, and visualization files.
5. `validate_dataset(dataset_name, subset)` — Executes `DataQualityEngine` and returns heuristic score, warnings, and recommendations.
6. `get_data_quality_report(dataset_name, subset)` — Retrieves saved data quality JSON report (or runs validation if absent).
7. `detect_sensor_anomalies(dataset_name, subset)` — Non-destructive scan for IQR/Z-score outliers, constant sensors, and temporal step spikes.
8. `preprocess_dataset(dataset_name, config, subset, approved)` — Executes leakage-free preprocessing (`approved=False` blocked when `require_explicit_approval=True`).
9. `generate_sensor_features(dataset_name, config, subset, use_processed_splits, approved)` — Executes causal feature engineering and writes feature catalogs.

---

## 4. LLM Provider Abstraction (`agents/data_intelligence/agent.py`)

`create_llm_client(provider, model)` supports:
- **Groq:** `NEUROTWIN_LLM_PROVIDER=groq` using `GROQ_API_KEY` (`llama-3.3-70b-versatile` default via OpenAI-compatible Groq endpoint).
- **Google Gemini:** `NEUROTWIN_LLM_PROVIDER=gemini` using `GEMINI_API_KEY` or `GOOGLE_API_KEY` (`gemini-2.5-flash` default via `ChatGoogleGenerativeAI`).
- **`auto` mode:** Detects `GROQ_API_KEY` first, then `GEMINI_API_KEY` / `GOOGLE_API_KEY`. If neither is set, raises `LLMProviderConfigurationError` clearly without failing silently or fabricating responses.
