"""Ollama support helpers (health checks, errors, demo fallback).

This project is designed to run fully locally using Ollama. However, in
employer-facing demos or constrained environments, Ollama may not be installed
or running. This module centralizes:
- A lightweight reachability check
- A clear, actionable error message
- A small demo-mode fallback (opt-in) so the UI can still be explored
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import requests


class OllamaUnavailableError(RuntimeError):
    """Raised when Ollama is required but unavailable."""


@dataclass(frozen=True)
class OllamaStatus:
    reachable: bool
    base_url: str
    detail: Optional[str] = None


def is_demo_mode_enabled() -> bool:
    """Return True when demo mode is enabled via env var.

    Demo mode allows returning deterministic mock results when Ollama isn't
    available. This keeps the UI usable, but does not claim real model output.
    """

    return os.getenv("MENU_AI_DEMO_MODE", "").strip().lower() in {"1", "true", "yes", "on"}


def check_ollama(base_url: str, timeout_s: float = 0.8) -> OllamaStatus:
    """Check if an Ollama server is reachable.

    We use a cheap GET on `/api/tags` (available on Ollama servers) to avoid
    incurring model load or generation costs.
    """

    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        r = requests.get(url, timeout=timeout_s)
        if r.ok:
            return OllamaStatus(reachable=True, base_url=base_url)
        return OllamaStatus(reachable=False, base_url=base_url, detail=f"HTTP {r.status_code} from {url}")
    except requests.RequestException as exc:
        return OllamaStatus(reachable=False, base_url=base_url, detail=str(exc))


def unavailable_message(base_url: str) -> str:
    return (
        "Ollama is not available, so model-based analysis can't run.\n"
        f"- Expected Ollama server at: {base_url}\n"
        "- Install Ollama: https://ollama.com/download\n"
        "- Start the server: `ollama serve`\n"
        "- Pull a vision model (example): `ollama pull llava:7b`\n"
        "- Optional: set `MENU_AI_DEMO_MODE=1` to use demo/mock results."
    )


def demo_menu_response(model_label: str = "demo") -> Dict[str, Any]:
    """Deterministic demo payload matching the API schema."""

    return {
        "model": model_label,
        "runtime_ms": 0,
        "dishes": [
            {
                "name": "Chana Masala",
                "category": "Mains",
                "price": "$12.00",
                "tags": {
                    "veg": True,
                    "vegan": True,
                    "nonveg": False,
                    "dairy": False,
                    "nuts": None,
                    "eggs": False,
                    "seafood": False,
                    "spicy": True,
                    "gluten_free": None,
                },
                "explanation": "A spicy chickpea curry; vegan and vegetarian.",
                "confidence": 0.5,
            },
            {
                "name": "Caesar Salad",
                "category": "Salads",
                "price": "$9.50",
                "tags": {
                    "veg": False,
                    "vegan": False,
                    "nonveg": True,
                    "dairy": True,
                    "nuts": None,
                    "eggs": True,
                    "seafood": False,
                    "spicy": False,
                    "gluten_free": None,
                },
                "explanation": "A salad with dairy and egg; not vegetarian.",
                "confidence": 0.5,
            },
        ],
    }

