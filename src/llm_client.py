"""
OpenAI Structured Output Client with Validation & Failure Handling
==================================================================
Provides a resilient wrapper around the official `openai` SDK for structured
Pydantic outputs, automatic retries on validation/API errors, latency tracking,
and graceful offline detection when OPENAI_API_KEY is unset.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional, Type, TypeVar
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LLMUnavailableError(RuntimeError):
    """Raised when the OpenAI client cannot be initialized or fails after retries."""


class OpenAIStructuredClient:
    """
    Calls OpenAI Chat Completions with Pydantic structured output parsing,
    bounded retries, and explicit error accounting.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        temperature: float = 0.2,
        max_retries: int = 2,
        timeout: float = 30.0,
        client: Optional[Any] = None,
    ):
        self.model = model
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY")
        self.temperature = temperature
        self.max_retries = max_retries
        self.timeout = timeout
        self._client = client
        self.call_stats: Dict[str, Any] = {
            "calls": 0,
            "failures": 0,
            "total_latency_s": 0.0,
        }

    @property
    def is_configured(self) -> bool:
        return self._client is not None or bool(self.api_key)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise LLMUnavailableError("OPENAI_API_KEY is not configured.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMUnavailableError("openai package is not installed.") from exc

        self._client = OpenAI(api_key=self.api_key, timeout=self.timeout)
        return self._client

    def parse_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[T],
    ) -> T:
        """
        Executes a structured LLM call validated against `response_schema`.
        Retries transient API or JSON/Pydantic validation errors up to `max_retries`.
        """
        client = self._get_client()
        last_error: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            t0 = time.time()
            self.call_stats["calls"] += 1
            try:
                parse_fn = getattr(client.chat.completions, "parse", None)
                if parse_fn is None:
                    parse_fn = client.beta.chat.completions.parse
                completion = parse_fn(
                    model=self.model,
                    temperature=self.temperature,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format=response_schema,
                )
                self.call_stats["total_latency_s"] += time.time() - t0
                message = completion.choices[0].message

                parsed = getattr(message, "parsed", None)
                if parsed is not None:
                    if isinstance(parsed, response_schema):
                        return parsed
                    return response_schema.model_validate(parsed)

                content = getattr(message, "content", None)
                if content:
                    return response_schema.model_validate_json(content)

                raise ValueError("Empty structured response returned by OpenAI.")
            except (ValidationError, ValueError, Exception) as exc:
                self.call_stats["total_latency_s"] += time.time() - t0
                self.call_stats["failures"] += 1
                last_error = exc
                if attempt >= self.max_retries:
                    break

        raise LLMUnavailableError(
            f"OpenAI structured call failed after {self.max_retries + 1} attempts: {last_error}"
        )
