"""LangGraph state definition for the Data Intelligence Agent."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State passed across LangGraph nodes during Data Intelligence execution."""

    messages: Annotated[list[BaseMessage], add_messages]
    dataset_context: str | None
    approval_granted: bool
    execution_log: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    errors: list[str]
