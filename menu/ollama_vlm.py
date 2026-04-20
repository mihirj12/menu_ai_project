"""Ollama VLM wrapper for extracting structured dish information from menu images.

This module defines a `MenuVLM` class that wraps the Ollama HTTP API to
perform a single vision–language pass over a menu image. The model
produces a JSON structure describing the dishes on the menu, including
dietary tags, a short explanation and a confidence score. The JSON is
strictly validated against a schema using the `jsonschema` library and
an automatic repair pass is attempted if the model returns invalid JSON.

The class supports loading a local image, encoding it as base64 and
sending it to the `llava:7b` model via the `/api/chat` endpoint. The
system and user prompts are crafted to elicit concise CEFR‐B1 level
English, avoid calorie estimates and represent uncertainty with `null`.
"""

from __future__ import annotations

import base64
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import requests
from jsonschema import Draft7Validator, ValidationError


# Configure a module level logger. Consumers of this module can reconfigure
# logging as appropriate for their application.
logger = logging.getLogger(__name__)


def load_image_as_base64(image_path: str | Path) -> str:
    """Load an image from disk and return its base64 encoded representation.

    Parameters
    ----------
    image_path : str | Path
        Path to the image file on disk.

    Returns
    -------
    str
        Base64 encoded string of the image contents.
    """
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    with image_path.open("rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    return encoded


def build_json_schema() -> Dict[str, Any]:
    """Return the JSON schema describing the expected menu output structure.

    The schema enforces that the top level object contains a `dishes`
    property which is an array of dish objects. Each dish object must
    contain a `name` string, a `tags` object, an `explanation` string
    and a numeric `confidence`. The `tags` object contains several
    boolean or null fields describing dietary attributes. This schema
    follows the example provided in the project description and can
    easily be extended if additional fields are required in the future.
    """
    return {
        "type": "object",
        "properties": {
            "dishes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "tags": {
                            "type": "object",
                            "properties": {
                                "veg": {"type": ["boolean", "null"]},
                                "vegan": {"type": ["boolean", "null"]},
                                "nonveg": {"type": ["boolean", "null"]},
                                "dairy": {"type": ["boolean", "null"]},
                                "nuts": {"type": ["boolean", "null"]},
                                "eggs": {"type": ["boolean", "null"]},
                                "seafood": {"type": ["boolean", "null"]},
                                "spicy": {"type": ["boolean", "null"]},
                                "gluten_free": {"type": ["boolean", "null"]},
                            },
                            "required": ["veg","vegan","nonveg","dairy","nuts","eggs","seafood","spicy","gluten_free"],
                        },
                        "explanation": {"type": "string"},
                        "confidence": {"type": "number"},
                        # ⬇️ new optional fields
                        "price": {"type": ["string", "null"]},
                        "category": {"type": ["string", "null"]},
                    },
                    "required": ["name", "tags", "explanation", "confidence"],
                },
            }
        },
        "required": ["dishes"],
    }


@dataclass
class MenuVLM:
    """Wrapper around the Ollama vision–language model for menu extraction."""

    model: str = "gemma3:latest"
    base_url: str = "http://127.0.0.1:11434"
    timeout: int = 300  # seconds

    def __post_init__(self) -> None:
        # Precompile the JSON schema validator once.
        self.schema: Dict[str, Any] = build_json_schema()
        self.validator: Draft7Validator = Draft7Validator(self.schema)
        # Prepare static prompts. Keeping them here avoids reconstructing
        # strings on every call.
        self.system_prompt = (
              "You read menu photos and return STRICT JSON only. "
            "For each dish line, extract: name (string), tags (object of booleans or null), "
            "explanation (one CEFR-B1 sentence, never a price), confidence (0..1 number), "
            "price (string like \"$12.99\" or null), category (string section header or null). "
            "NEVER put prices into explanation. NEVER output section headers as dish names. "
            "You are an expert vision-language assistant for reading menus from photos. "
            "For each dish, return JSON with: name, tags, explanation (CEFR-B1), confidence. "
            "Also include price (string like '$12.99' if visible, else null) and category "
            "(the section/heading this dish appears under, or null). Avoid calories; use null for unknown."
        )
        # The user prompt instructs the model to produce only JSON and reminds it
        # of the schema it must adhere to. The explicit schema is provided via
        # the API `format` parameter, but including this hint in the prompt
        # improves reliability.
        self.user_prompt = (
            "Analyze the menu image and return ONLY the JSON that matches the schema. "
            "Include price if visible near the dish line, keep currency symbol if shown. "
            "Infer category from the section header above the dish if present."
        )

    def _call_ollama(self, messages: List[Dict[str, Any]], schema: Dict[str, Any]) -> Dict[str, Any]:
        """Internal helper to call the Ollama chat endpoint.

        Parameters
        ----------
        messages : List[Dict[str, Any]]
            A list of chat messages as required by the Ollama API. Should
            include at least a system and user message.
        schema : Dict[str, Any]
            JSON schema describing the expected response. This is passed to
            the `format` field of the API request so that the model knows
            exactly what to produce.

        Returns
        -------
        Dict[str, Any]
            The parsed JSON object returned by the model. If the model returns
            invalid JSON or the JSON does not conform to the schema, an
            exception will be raised.
        """
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": schema,
            # Keep temperature low for more deterministic output. Models may
            # otherwise drift and invent extraneous information.
            "options": {"temperature": 0.1},
        }
        logger.debug("Sending request to Ollama: %s", payload)
        try:
            resp = requests.post(url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.exception("Failed to contact Ollama API")
            raise RuntimeError(f"Failed to contact Ollama API: {exc}") from exc
        data = resp.json()
        # The message content contains the model's reply. When `format` is a
        # JSON schema the content will itself be a JSON string. We parse it
        # into a Python object here.
        try:
            content = data["message"]["content"]
        except KeyError as exc:
            logger.error("Unexpected response structure from Ollama: %s", data)
            raise RuntimeError("Unexpected response structure from Ollama") from exc
        # Sometimes the model will embed code fences or whitespace. Strip
        # extraneous characters before attempting JSON parsing.
        content_stripped = content.strip()
        # Remove code fences if present
        if content_stripped.startswith("```"):
            # assume format ```json\n...\n```
            lines = content_stripped.splitlines()
            # drop first and last fence lines
            content_stripped = "\n".join(lines[1:-1]).strip()
        try:
            parsed = json.loads(content_stripped)
        except json.JSONDecodeError as exc:
            logger.warning("Model output is not valid JSON: %s", content_stripped)
            raise RuntimeError("Model output is not valid JSON") from exc
        # Validate against the schema
        try:
            self.validator.validate(parsed)
        except ValidationError as exc:
            logger.warning("Model output failed schema validation: %s", exc)
            raise
        return parsed

    def analyze_image(self, image_path: str | Path) -> Dict[str, Any]:
        """Analyse a menu image and return structured dish information.

        This method performs a single call to the Ollama VLM to extract
        structured dish information. If the returned JSON is invalid or does not
        match the schema, a second attempt is made using the validator error
        message to prompt the model for a corrected output.

        Parameters
        ----------
        image_path : str | Path
            Path to the menu image on disk.

        Returns
        -------
        Dict[str, Any]
            A dictionary matching the schema defined in `build_json_schema()`.

        Raises
        ------
        RuntimeError
            If the model fails to return valid JSON after a repair attempt.
        """
        image_b64 = load_image_as_base64(image_path)
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.user_prompt, "images": [image_b64]},
        ]
        try:
            result = self._call_ollama(messages, self.schema)
            return result
        except (RuntimeError, ValidationError) as exc:
            logger.info("First attempt failed, attempting auto‑repair: %s", exc)
            # Compose a new prompt describing the error and ask for corrected JSON
            error_message = str(exc)
            repair_prompt = (
                "The previous JSON output did not match the expected schema or "
                "was invalid. Error details: " + error_message + ".\n"
                "Please return only valid JSON that conforms to the schema."
            )
            # Include the invalid response in the user prompt to give the model
            # context about what went wrong. We avoid including the image
            # again to reduce latency – the model can reason over the textual
            # output instead.
            messages_repair = [
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": repair_prompt,
                },
            ]
            try:
                repaired = self._call_ollama(messages_repair, self.schema)
                return repaired
            except Exception as exc2:
                logger.error("Auto‑repair attempt failed: %s", exc2)
                raise RuntimeError(
                    f"Model returned invalid JSON even after repair: {exc2}"
                ) from exc2