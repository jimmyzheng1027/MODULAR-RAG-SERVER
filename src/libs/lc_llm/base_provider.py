"""Abstract base class for LangChain provider configuration mappers.

Each provider implements this interface to translate settings.yaml
configuration into kwargs for LangChain's ``init_chat_model`` /
``init_embeddings`` factory functions.

A single provider class covers **all three model types** (LLM, Vision
LLM, Embedding) so that adding a new provider only requires one file.
"""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.core.settings import Settings


class BaseProviderConfig(ABC):
    """Maps ``settings.yaml`` values to LangChain factory parameters.

    Subclasses **must** implement:

    * :meth:`get_model_provider`
    * :meth:`get_required_package`
    * :meth:`build_llm_kwargs`

    And **may** override:

    * :meth:`build_vision_kwargs`  (defaults to ``NotImplementedError``)
    * :meth:`build_embedding_kwargs`  (defaults to ``NotImplementedError``)

    To add a new provider, subclass this and register via
    ``LCLLMFactory.register()``.

    Providers that are not supported by ``init_chat_model`` / ``init_embeddings``
    (e.g. DashScope) can set ``USES_DIRECT_INSTANTIATION = True`` and implement
    ``create_llm_directly``, ``create_vision_llm_directly``, ``create_embedding_directly``.
    """

    USES_DIRECT_INSTANTIATION: bool = False
    """If True, the factory will call create_*_directly() instead of init_chat_model."""

    # ------------------------------------------------------------------
    # Required overrides
    # ------------------------------------------------------------------

    @abstractmethod
    def get_model_provider(self) -> str:
        """Return the ``model_provider`` / ``provider`` string.

        Examples: ``"openai"``, ``"ollama"``, ``"anthropic"``.
        """

    @abstractmethod
    def get_required_package(self) -> str:
        """Return the pip package required by this provider.

        Example: ``"langchain-openai"``.
        """

    @abstractmethod
    def build_llm_kwargs(
        self,
        settings: Settings,
        **overrides: Any,
    ) -> dict[str, Any]:
        """Build kwargs for ``init_chat_model`` (text LLM).

        Reads from ``settings.llm``.
        The returned dict **must** contain a ``"model"`` key.
        """

    # ------------------------------------------------------------------
    # Optional overrides (Vision LLM / Embedding)
    # ------------------------------------------------------------------

    def build_vision_kwargs(
        self,
        settings: Settings,
        **overrides: Any,
    ) -> dict[str, Any]:
        """Build kwargs for ``init_chat_model`` (vision LLM).

        Reads from ``settings.vision_llm``.
        The returned dict **must** contain a ``"model"`` key.

        Override in subclasses that support vision.
        """
        raise NotImplementedError(
            f"Provider '{self.get_model_provider()}' does not support Vision LLM. "
            f"Override build_vision_kwargs() to add support."
        )

    def build_embedding_kwargs(
        self,
        settings: Settings,
        **overrides: Any,
    ) -> dict[str, Any]:
        """Build kwargs for ``init_embeddings``.

        Reads from ``settings.embedding``.
        The returned dict **must** contain a ``"model"`` key.

        Override in subclasses that support embeddings.
        """
        raise NotImplementedError(
            f"Provider '{self.get_model_provider()}' does not support Embedding. "
            f"Override build_embedding_kwargs() to add support."
        )

    # ------------------------------------------------------------------
    # Dependency check (shared)
    # ------------------------------------------------------------------

    def check_dependency(self) -> None:
        """Verify that the provider's integration package is installed.

        Raises:
            ImportError: with a ``pip install`` hint when missing.
        """
        pkg = self.get_required_package()
        module_name = pkg.replace("-", "_")
        try:
            importlib.import_module(module_name)
        except ImportError as exc:
            raise ImportError(
                f"Provider '{self.get_model_provider()}' requires the "
                f"'{pkg}' package.  Install it with:\n\n"
                f"    pip install {pkg}\n"
            ) from exc
