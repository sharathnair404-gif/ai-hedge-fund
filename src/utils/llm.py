"""Helper functions for LLM interactions with graceful fallbacks."""

import json
import os
from typing import Any, Dict, Optional, Tuple

import httpx
from pydantic import BaseModel

from src.graph.state import AgentState
from src.llm.models import ModelProvider, get_model, get_model_info
from src.utils.progress import progress

_availability_cache: Dict[Tuple[str, int], bool] = {}
_availability_warnings: set[Tuple[str, str]] = set()


def call_llm(
    prompt: Any,
    pydantic_model: type[BaseModel],
    agent_name: str | None = None,
    state: AgentState | None = None,
    max_retries: int = 3,
    default_factory=None,
) -> BaseModel:
    """
    Make an LLM call with retry logic, returning safe defaults if the model is unavailable.
    """

    if state and agent_name:
        model_name, model_provider = get_agent_model_config(state, agent_name)
    else:
        model_name = "gpt-4.1"
        model_provider = "OPENAI"

    api_keys = _extract_api_keys(state)

    if _should_use_mock_llm(model_name, model_provider, api_keys, agent_name):
        return _build_default_response(pydantic_model, default_factory)

    model_info = get_model_info(model_name, model_provider)

    try:
        llm = get_model(model_name, model_provider, api_keys)
    except Exception as exc:
        _log_provider_warning(model_name, model_provider, f"LLM unavailable ({exc}). Falling back to default signals.")
        return _build_default_response(pydantic_model, default_factory)

    if not (model_info and not model_info.has_json_mode()):
        llm = llm.with_structured_output(pydantic_model, method="json_mode")

    for attempt in range(max_retries):
        try:
            result = llm.invoke(prompt)
            if model_info and not model_info.has_json_mode():
                parsed_result = extract_json_from_response(result.content)
                if parsed_result:
                    return pydantic_model(**parsed_result)
            else:
                return result
        except Exception as exc:
            if agent_name:
                progress.update_status(agent_name, None, f"Error - retry {attempt + 1}/{max_retries}")

            if attempt == max_retries - 1:
                print(f"Error in LLM call after {max_retries} attempts: {exc}")
                return _build_default_response(pydantic_model, default_factory)

    return create_default_response(pydantic_model)


def create_default_response(model_class: type[BaseModel]) -> BaseModel:
    """Create a safe default response based on the model schema."""
    default_values = {}
    for field_name, field in model_class.model_fields.items():
        if field.annotation == str:
            default_values[field_name] = "Error in analysis, using default"
        elif field.annotation == float:
            default_values[field_name] = 0.0
        elif field.annotation == int:
            default_values[field_name] = 0
        elif hasattr(field.annotation, "__origin__") and field.annotation.__origin__ == dict:
            default_values[field_name] = {}
        else:
            if hasattr(field.annotation, "__args__"):
                default_values[field_name] = field.annotation.__args__[0]
            else:
                default_values[field_name] = None

    return model_class(**default_values)


def extract_json_from_response(content: str) -> dict | None:
    """Extract JSON from a markdown-formatted response."""
    try:
        json_start = content.find("```json")
        if json_start != -1:
            json_text = content[json_start + 7 :]
            json_end = json_text.find("```")
            if json_end != -1:
                json_text = json_text[:json_end].strip()
                return json.loads(json_text)
    except Exception as exc:
        print(f"Error extracting JSON from response: {exc}")
    return None


def get_agent_model_config(state, agent_name):
    """
    Get model configuration for a specific agent from the state.
    Falls back to global configuration if an agent-specific override is not available.
    """
    request = state.get("metadata", {}).get("request")

    if request and hasattr(request, "get_agent_model_config"):
        model_name, model_provider = request.get_agent_model_config(agent_name)
        if model_name and model_provider:
            return model_name, model_provider.value if hasattr(model_provider, "value") else str(model_provider)

    model_name = state.get("metadata", {}).get("model_name") or "gpt-4.1"
    model_provider = state.get("metadata", {}).get("model_provider") or "OPENAI"

    if hasattr(model_provider, "value"):
        model_provider = model_provider.value

    return model_name, model_provider


def _extract_api_keys(state: Optional[AgentState]) -> Optional[Dict[str, str]]:
    """Extract API keys from state metadata if they exist."""
    if not state:
        return None
    request = state.get("metadata", {}).get("request")
    if request and hasattr(request, "api_keys"):
        return request.api_keys
    return None


def _should_use_mock_llm(
    model_name: str,
    model_provider: str,
    api_keys: Optional[Dict[str, str]],
    agent_name: Optional[str],
) -> bool:
    """Determine whether to bypass live LLM calls."""
    forced_mode = os.getenv("AI_HEDGE_FUND_LLM_MODE", "").strip().lower()
    if forced_mode in {"mock", "offline", "disabled"}:
        _log_provider_warning(model_name, model_provider, "LLM disabled via AI_HEDGE_FUND_LLM_MODE.")
        if agent_name:
            progress.update_status(agent_name, None, "Using offline LLM fallback")
        return True

    provider_value = _normalize_provider(model_provider)

    if provider_value == ModelProvider.GOOGLE.value:
        google_key = (api_keys or {}).get("GOOGLE_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not google_key:
            _log_provider_warning(model_name, model_provider, "Missing GOOGLE_API_KEY. Falling back to default signals.")
            return True
        if not _is_google_model_available(model_name, google_key):
            _log_provider_warning(
                model_name,
                model_provider,
                "Google Generative AI model unavailable or API key lacks access. Using default signals instead.",
            )
            return True

    return False


def _build_default_response(model_class: type[BaseModel], default_factory):
    """Return a default response using provided factory or schema-based fallback."""
    if default_factory:
        return default_factory()
    return create_default_response(model_class)


def _normalize_provider(provider: str) -> str:
    """Normalize provider identifiers to match enum values."""
    if isinstance(provider, ModelProvider):
        return provider.value

    value = str(provider or "").strip()
    for candidate in ModelProvider:
        if value.lower() == candidate.value.lower():
            return candidate.value
    return value


def _is_google_model_available(model_name: str, api_key: str) -> bool:
    """Check whether a Google Generative AI model is accessible with the given key."""
    cache_key = (model_name, hash(api_key))
    if cache_key in _availability_cache:
        return _availability_cache[cache_key]

    model_path = model_name if model_name.startswith("models/") else f"models/{model_name}"
    url = f"https://generativelanguage.googleapis.com/v1beta/{model_path}"
    available = False
    try:
        response = httpx.get(url, params={"key": api_key}, timeout=5.0)
        available = response.status_code == 200
    except Exception:
        available = False

    _availability_cache[cache_key] = available
    return available


def _log_provider_warning(model_name: str, model_provider: str, message: str) -> None:
    """Emit a warning about falling back to default behaviour, but only once per provider/model combo."""
    provider_value = _normalize_provider(model_provider)
    key = (provider_value, model_name)
    if key in _availability_warnings:
        return
    _availability_warnings.add(key)
    print(f"[LLM Fallback] {provider_value}::{model_name} -> {message}")
