"""LangGraph StateGraph construction for the NeuroTwin-AI Data Intelligence Agent."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from agents.data_intelligence.prompts import SYSTEM_PROMPT
from agents.data_intelligence.state import AgentState


def build_data_intelligence_graph(
    llm: BaseChatModel,
    tools: list[BaseTool],
) -> Any:
    """Compile a LangGraph tool-calling agent graph with execution logging."""
    llm_with_tools = llm.bind_tools(tools)
    tool_node = ToolNode(tools)

    def agent_node(state: AgentState) -> dict[str, Any]:
        messages = state["messages"]
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT), *messages]
        response = llm_with_tools.invoke(messages)
        log_entry = {
            "node": "agent",
            "has_tool_calls": bool(getattr(response, "tool_calls", None)),
            "tool_calls": [tc.get("name") for tc in getattr(response, "tool_calls", []) or []],
        }
        return {
            "messages": [response],
            "execution_log": [*state.get("execution_log", []), log_entry],
        }

    def logged_tools_node(state: AgentState) -> dict[str, Any]:
        result = tool_node.invoke(state)
        tool_messages = result.get("messages", [])
        parsed_results = list(state.get("tool_results", []))
        errors = list(state.get("errors", []))
        logs = list(state.get("execution_log", []))

        for msg in tool_messages:
            if isinstance(msg, ToolMessage):
                try:
                    payload = json.loads(msg.content) if isinstance(msg.content, str) else msg.content
                except Exception:  # noqa: BLE001
                    payload = {"tool_name": msg.name, "success": False, "raw": str(msg.content)}
                parsed_results.append(payload)
                if isinstance(payload, dict) and not payload.get("success", True):
                    errors.append(str(payload.get("error") or payload.get("summary")))
                logs.append({
                    "node": "tools",
                    "tool_name": msg.name,
                    "success": payload.get("success") if isinstance(payload, dict) else False,
                })

        return {
            "messages": tool_messages,
            "tool_results": parsed_results,
            "errors": errors,
            "execution_log": logs,
        }

    def route_after_agent(state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", logged_tools_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()
