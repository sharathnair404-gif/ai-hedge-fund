"""
Utility CLI for running individual agents in isolation.

This lets you inspect an agent's output without spinning up the full
workflow or triggering unintended LLM calls.
"""

from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any, Callable, Dict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage

from src.agents.portfolio_manager import portfolio_management_agent
from src.agents.risk_manager import risk_management_agent
from src.graph.state import AgentState
from src.utils.analysts import get_analyst_nodes


load_dotenv()


@dataclass
class AgentHarness:
    """Description for a testable agent."""

    node_name: str
    handler: Callable[[AgentState], dict]


def _list_available_agents() -> Dict[str, AgentHarness]:
    """Return all agents that can be executed in isolation."""
    nodes = {
        key: AgentHarness(node_name=node, handler=func)
        for key, (node, func) in get_analyst_nodes().items()
    }

    # Expose infrastructure agents as well for completeness.
    nodes.setdefault(
        "risk_management_agent",
        AgentHarness("risk_management_agent", risk_management_agent),
    )
    nodes.setdefault(
        "portfolio_manager",
        AgentHarness("portfolio_manager", portfolio_management_agent),
    )
    return nodes


class _MockRequest(SimpleNamespace):
    """Provide just enough surface for get_agent_model_config / api_keys."""

    def get_agent_model_config(self, agent_name: str):
        return None, None


def _collect_api_keys() -> Dict[str, str]:
    """Collect any known API keys from the environment."""
    prefixes = ["API_KEY", "TOKEN", "SECRET"]
    keys: Dict[str, str] = {}
    for key, value in os.environ.items():
        if any(s in key for s in prefixes) and value:
            keys[key] = value
    return keys


def create_mock_state(
    tickers: list[str],
    start_date: str | None = None,
    end_date: str | None = None,
    *,
    show_reasoning: bool,
    starting_cash: float,
) -> AgentState:
    """Create a minimal AgentState compatible with all agents."""
    end = (
        datetime.strptime(end_date, "%Y-%m-%d")
        if end_date
        else datetime.utcnow()
    )
    start = (
        datetime.strptime(start_date, "%Y-%m-%d")
        if start_date
        else end - timedelta(days=365)
    )

    metadata = {
        "show_reasoning": show_reasoning,
        "model_name": os.getenv("AI_HEDGE_FUND_TEST_MODEL", "mock-model"),
        "model_provider": os.getenv("AI_HEDGE_FUND_TEST_PROVIDER", "Mock"),
        "request": _MockRequest(api_keys=_collect_api_keys()),
    }

    state: AgentState = {
        "messages": [],
        "data": {
            "tickers": tickers,
            "portfolio": {
                "cash": starting_cash,
                "positions": {
                    symbol: {
                        "long": 0,
                        "short": 0,
                        "long_cost_basis": 0.0,
                        "short_cost_basis": 0.0,
                    }
                    for symbol in tickers
                },
                "margin_requirement": 0.0,
                "margin_used": 0.0,
            },
            "start_date": start.strftime("%Y-%m-%d"),
            "end_date": end.strftime("%Y-%m-%d"),
            "analyst_signals": {},
        },
        "metadata": metadata,
    }
    return state


def _serialize(obj: Any) -> Any:
    """Convert agent outputs to JSON-friendly structures."""
    if isinstance(obj, BaseMessage):
        return {"type": obj.type, "content": obj.content}
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "__dict__"):
        return {k: _serialize(v) for k, v in obj.__dict__.items()}
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_serialize(item) for item in obj]
    if isinstance(obj, datetime):
        return obj.isoformat()
    return obj


def run_agent(agent_key: str, tickers: list[str], args) -> None:
    """Execute a single agent and pretty-print its output."""
    agents = _list_available_agents()
    if agent_key not in agents:
        print(f"Unknown agent '{agent_key}'. Available: {list(agents.keys())}")
        return

    if args.llm_mode and args.llm_mode not in {"online", "live"}:
        os.environ["AI_HEDGE_FUND_LLM_MODE"] = args.llm_mode
    else:
        os.environ.pop("AI_HEDGE_FUND_LLM_MODE", None)

    state = create_mock_state(
        tickers,
        start_date=args.start_date,
        end_date=args.end_date,
        show_reasoning=args.show_reasoning,
        starting_cash=args.cash,
    )

    # Work on a copy so we can show before/after.
    before = deepcopy(state)
    harness = agents[agent_key]

    print(f"\n=== Running {agent_key} on {tickers} ===")
    print("\n--- Initial State ---")
    print(json.dumps(_serialize(before), indent=2))

    result = harness.handler(state)

    print("\n--- Result (Agent Return Value) ---")
    print(json.dumps(_serialize(result), indent=2))

    print("\n--- Updated State ---")
    print(json.dumps(_serialize(state), indent=2))
    print("\nDone.\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run individual hedge-fund agents in isolation."
    )
    parser.add_argument(
        "agent",
        choices=sorted(_list_available_agents().keys()),
        help="Agent key to run (e.g. fundamentals_analyst).",
    )
    parser.add_argument(
        "-t",
        "--tickers",
        nargs="+",
        default=["AAPL"],
        help="Tickers to include in the mock state.",
    )
    parser.add_argument(
        "--start-date",
        help="Override start date (YYYY-MM-DD). Defaults to 90 days before end-date.",
    )
    parser.add_argument(
        "--end-date",
        help="Override end date (YYYY-MM-DD). Defaults to today.",
    )
    parser.add_argument(
        "--cash",
        type=float,
        default=100_000.0,
        help="Initial cash balance for the mock portfolio.",
    )
    parser.add_argument(
        "--llm-mode",
        choices=["mock", "offline", "disabled", "online", "live"],
        default="mock",
        help=(
            "Mode to run LLM calls in. "
            "'mock' (default) disables network usage; "
            "'online'/'live' allow real calls."
        ),
    )
    parser.add_argument(
        "--show-reasoning",
        action="store_true",
        help="Enable verbose reasoning logs where supported.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_agent(args.agent, args.tickers, args)


if __name__ == "__main__":
    main()
