"""LLM provider abstraction and Data Intelligence Agent entrypoint."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage

from agents.data_intelligence.graph import build_data_intelligence_graph
from agents.data_intelligence.schemas import AgentExecutionResponse
from agents.data_intelligence.tools import DataIntelligenceToolkit
from src.utils.config import PathConfig
from src.utils.logging_config import get_logger

logger = get_logger("agent.data_intelligence")


class LLMProviderConfigurationError(RuntimeError):
    """Raised when no LLM provider API key is configured for natural-language reasoning."""


def create_llm_client(
    provider: str | None = None,
    model: str | None = None,
    temperature: float = 0.0,
) -> tuple[BaseChatModel, str, str]:
    """Instantiate a LangChain BaseChatModel for Groq or Gemini without changing agent architecture."""
    chosen = (provider or os.getenv("NEUROTWIN_LLM_PROVIDER", "auto")).lower().strip()

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()

    if chosen == "auto":
        if groq_key:
            chosen = "groq"
        elif gemini_key:
            chosen = "gemini"
        else:
            raise LLMProviderConfigurationError(
                "No LLM API key found. Set GROQ_API_KEY or GEMINI_API_KEY (or GOOGLE_API_KEY) in .env "
                "or environment variables to run natural-language LangGraph queries."
            )

    if chosen == "groq":
        if not groq_key:
            raise LLMProviderConfigurationError("NEUROTWIN_LLM_PROVIDER='groq' requires GROQ_API_KEY.")
        from langchain_openai import ChatOpenAI

        model_name = model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        llm = ChatOpenAI(
            model=model_name,
            api_key=groq_key,
            base_url="https://api.groq.com/openai/v1",
            temperature=temperature,
        )
        return llm, "groq", model_name

    if chosen == "gemini":
        if not gemini_key:
            raise LLMProviderConfigurationError(
                "NEUROTWIN_LLM_PROVIDER='gemini' requires GEMINI_API_KEY or GOOGLE_API_KEY."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        model_name = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=gemini_key,
            temperature=temperature,
        )
        return llm, "gemini", model_name

    raise ValueError(f"Unsupported LLM provider '{chosen}'. Supported: 'groq', 'gemini', 'auto'.")


class DataIntelligenceAgent:
    """High-level interface to the LangGraph Data Intelligence Agent."""

    def __init__(
        self,
        paths: PathConfig | None = None,
        provider: str | None = None,
        model: str | None = None,
        llm: BaseChatModel | None = None,
        require_explicit_approval: bool = False,
    ) -> None:
        self.paths = paths or PathConfig()
        self.paths.ensure_all()
        self.provider = provider
        self.model = model
        self._custom_llm = llm
        self.toolkit = DataIntelligenceToolkit(
            paths=self.paths,
            require_explicit_approval=require_explicit_approval,
        )
        self.tools = self.toolkit.build_tools()
        self.tool_map = {t.name: t for t in self.tools}

    def run(
        self,
        query: str,
        dataset_context: str | None = None,
        approval_granted: bool = True,
    ) -> AgentExecutionResponse:
        """Execute a natural-language data intelligence request through LangGraph."""
        if self._custom_llm is not None:
            llm = self._custom_llm
            provider_used = self.provider or "custom"
            model_used = self.model or getattr(llm, "model_name", "custom_llm")
        else:
            llm, provider_used, model_used = create_llm_client(
                provider=self.provider,
                model=self.model,
            )

        graph = build_data_intelligence_graph(llm=llm, tools=self.tools)
        initial_state = {
            "messages": [HumanMessage(content=query)],
            "dataset_context": dataset_context,
            "approval_granted": approval_granted,
            "execution_log": [],
            "tool_results": [],
            "errors": [],
        }

        final_state = graph.invoke(initial_state, config={"recursion_limit": 20})
        messages = final_state.get("messages", [])
        final_answer = ""
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                final_answer = str(msg.content)
                break

        tool_outputs = final_state.get("tool_results", [])
        tools_invoked = [
            str(item.get("tool_name")) for item in tool_outputs if isinstance(item, dict) and item.get("tool_name")
        ]
        recommendations: list[str] = []
        for item in tool_outputs:
            if isinstance(item, dict):
                data = item.get("data", {})
                if isinstance(data, dict) and isinstance(data.get("recommendations"), list):
                    recommendations.extend(str(r) for r in data["recommendations"])

        errors = final_state.get("errors", [])
        status = "completed_with_warnings" if errors else "completed"
        log_path = self._write_execution_log(
            query=query,
            provider=provider_used,
            model=model_used,
            execution_log=final_state.get("execution_log", []),
            tool_outputs=tool_outputs,
            errors=errors,
        )

        return AgentExecutionResponse(
            query=query,
            provider_used=provider_used,
            model_used=model_used,
            status=status,
            answer=final_answer,
            tools_invoked=tools_invoked,
            tool_outputs=tool_outputs,
            recommendations=list(dict.fromkeys(recommendations)),
            errors=errors,
            execution_log_path=str(log_path),
        )

    def _write_execution_log(
        self,
        query: str,
        provider: str,
        model: str,
        execution_log: list[dict[str, Any]],
        tool_outputs: list[dict[str, Any]],
        errors: list[str],
    ) -> Path:
        log_path = self.paths.logs_dir / "agent_executions.jsonl"
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "query": query,
            "provider": provider,
            "model": model,
            "execution_log": execution_log,
            "tools_invoked": [t.get("tool_name") for t in tool_outputs if isinstance(t, dict)],
            "errors": errors,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        return log_path
