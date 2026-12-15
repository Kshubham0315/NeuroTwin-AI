"""Tests for LangGraph Data Intelligence Agent, Pydantic tool validation, error handling, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ValidationError
from typer.testing import CliRunner

import main as cli_main
from agents.data_intelligence.agent import DataIntelligenceAgent, LLMProviderConfigurationError, create_llm_client
from agents.data_intelligence.schemas import DatasetNameInput, PreprocessDatasetInput
from agents.data_intelligence.tools import DataIntelligenceToolkit
from src.data.dataset_registry import DatasetRegistry


class FakeToolCallingChatModel(BaseChatModel):
    """Deterministic fake LangChain chat model for offline LangGraph execution tests."""

    @property
    def _llm_type(self) -> str:
        return "fake-tool-calling"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeToolCallingChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        if not tool_msgs:
            msg = AIMessage(
                content="",
                tool_calls=[
                    {"name": "validate_dataset", "args": {"dataset_name": "ai4i"}, "id": "call_val_1"}
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=msg)])

        payload = json.loads(str(tool_msgs[-1].content))
        summary = payload.get("summary", "Completed.")
        msg = AIMessage(content=f"Observed validation result: {summary}")
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_tool_input_validation_and_error_handling(populated_registry: DatasetRegistry) -> None:
    with pytest.raises(ValidationError):
        DatasetNameInput()  # type: ignore[call-arg]

    valid_in = PreprocessDatasetInput(dataset_name="ai4i", approved=False)
    assert valid_in.approved is False

    toolkit = DataIntelligenceToolkit(paths=populated_registry.paths, require_explicit_approval=True)
    tools = {t.name: t for t in toolkit.build_tools()}

    # All 9 required tools exist
    expected_tools = {
        "list_available_datasets",
        "inspect_dataset",
        "generate_eda_report",
        "validate_dataset",
        "detect_sensor_anomalies",
        "preprocess_dataset",
        "generate_sensor_features",
        "get_data_quality_report",
        "get_dataset_metadata",
    }
    assert expected_tools.issubset(set(tools.keys()))

    # Approval gate blocks unapproved preprocessing cleanly
    unapproved = json.loads(tools["preprocess_dataset"].invoke({"dataset_name": "ai4i", "approved": False}))
    assert unapproved["success"] is False
    assert "approval" in unapproved["error"].lower()

    # Unknown dataset returns structured error without crashing
    missing = json.loads(tools["inspect_dataset"].invoke({"dataset_name": "nonexistent_ds"}))
    assert missing["success"] is False
    assert "Unknown dataset" in missing["error"]

    # Anomaly detection & metadata inspection work cleanly
    meta = json.loads(tools["get_dataset_metadata"].invoke({"dataset_name": "ai4i"}))
    assert meta["success"] is True
    assert meta["data"]["num_records"] == 60

    anom = json.loads(tools["detect_sensor_anomalies"].invoke({"dataset_name": "ai4i"}))
    assert anom["success"] is True


def test_langgraph_agent_execution_and_provider_error(
    populated_registry: DatasetRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = DataIntelligenceAgent(
        paths=populated_registry.paths,
        provider="fake",
        model="fake-v1",
        llm=FakeToolCallingChatModel(),
    )
    resp = agent.run("Analyze the data quality of AI4I dataset")
    assert resp.status == "completed"
    assert "validate_dataset" in resp.tools_invoked
    assert "heuristic_data_quality_score" in resp.answer
    assert resp.execution_log_path and Path(resp.execution_log_path).exists()

    # Verify missing API key error is explicit
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(LLMProviderConfigurationError):
        create_llm_client(provider="auto")


def test_cli_commands_smoke(populated_registry: DatasetRegistry, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("main.PathConfig", lambda: populated_registry.paths)
    monkeypatch.setattr("src.data.dataset_registry.PathConfig", lambda: populated_registry.paths)

    runner = CliRunner()
    res_list = runner.invoke(cli_main.app, ["datasets", "list"])
    assert res_list.exit_code == 0
    assert "ai4i" in res_list.stdout

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    res_agent = runner.invoke(cli_main.app, ["agent", "--query", "Validate ai4i"])
    assert res_agent.exit_code == 2
    assert "LLM Configuration Required" in res_agent.stdout
