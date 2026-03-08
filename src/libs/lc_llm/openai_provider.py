"""OpenAI-compatible provider configuration mapper.

Covers the standard OpenAI API as well as any OpenAI-compatible
endpoint such as Alibaba DashScope, DeepSeek, etc.  The ``base_url``
parameter is the key to making one provider class work for all of them.

Supports all three model types: LLM, Vision LLM, and Embedding.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from src.libs.lc_llm.base_provider import BaseProviderConfig

if TYPE_CHECKING:
    from src.core.settings import Settings


class OpenAIProviderConfig(BaseProviderConfig):
    """Translate ``settings.yaml`` into kwargs for OpenAI-compatible models."""

    def get_model_provider(self) -> str:
        return "openai"

    def get_required_package(self) -> str:
        return "langchain-openai"

    # ------------------------------------------------------------------
    # Text LLM  (reads settings.llm)
    # ------------------------------------------------------------------

    def build_llm_kwargs(
        self,
        settings: Settings,
        **overrides: Any,
    ) -> dict[str, Any]:
        cfg = settings.llm

        kwargs: dict[str, Any] = {
            "model": overrides.get("model", cfg.model),
            "temperature": overrides.get("temperature", cfg.temperature),
            "max_tokens": overrides.get("max_tokens", cfg.max_tokens),
        }

        api_key = (
            overrides.get("api_key")
            or cfg.api_key
            or os.environ.get("OPENAI_API_KEY")
        )
        if api_key:
            kwargs["api_key"] = api_key

        base_url = overrides.get("base_url") or cfg.base_url
        if base_url:
            kwargs["base_url"] = base_url

        return kwargs

    # ------------------------------------------------------------------
    # Vision LLM  (reads settings.vision_llm)
    # ------------------------------------------------------------------

    # Default timeout for vision requests (image + prompt are slower than text-only)
    VISION_DEFAULT_TIMEOUT = 120

    def build_vision_kwargs(
        self,
        settings: Settings,
        **overrides: Any,
    ) -> dict[str, Any]:
        cfg = settings.vision_llm

        kwargs: dict[str, Any] = {
            "model": overrides.get("model", cfg.model),
        }

        api_key = (
            overrides.get("api_key")
            or cfg.api_key
            or os.environ.get("OPENAI_API_KEY")
        )
        if api_key:
            kwargs["api_key"] = api_key

        base_url = overrides.get("base_url") or getattr(cfg, "base_url", None) or getattr(cfg, "endpoint", None)
        if base_url:
            kwargs["base_url"] = base_url

        timeout = overrides.get("timeout") or getattr(cfg, "timeout", None)
        kwargs["timeout"] = int(timeout) if timeout is not None else self.VISION_DEFAULT_TIMEOUT

        return kwargs

    # ------------------------------------------------------------------
    # Embedding  (reads settings.embedding)
    # ------------------------------------------------------------------

    def build_embedding_kwargs(
        self,
        settings: Settings,
        **overrides: Any,
    ) -> dict[str, Any]:
        cfg = settings.embedding

        kwargs: dict[str, Any] = {
            "model": overrides.get("model", cfg.model),
        }

        api_key = (
            overrides.get("api_key")
            or cfg.api_key
            or os.environ.get("OPENAI_API_KEY")
        )
        if api_key:
            kwargs["api_key"] = api_key

        base_url = overrides.get("base_url") or cfg.base_url
        if base_url:
            kwargs["base_url"] = base_url
            # OpenAI-compatible endpoints (DashScope, etc.) don't accept
            # tokenised input; disable client-side tiktoken chunking.
            kwargs.setdefault("check_embedding_ctx_length", False)

        dimensions = overrides.get("dimensions") or cfg.dimensions
        if dimensions:
            kwargs["dimensions"] = dimensions

        return kwargs
