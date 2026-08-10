"""Provider abstractions for embeddings.

The FAQ assistant depends on an :class:`Embedder` *interface*, never on a
concrete SDK. This is the abstraction the challenge explicitly asks for
("swapping models, changing providers ... is easier when you have a well
implemented level of abstraction"). Two implementations are shipped:

* :class:`OpenAIEmbedder` — the production backend (``text-embedding-3-small``
  via ``langchain-openai``).
* :class:`StubEmbedder` — a deterministic, dependency-free, offline embedder
  used by the test suite and for local development. It produces lexically
  meaningful vectors (feature hashing over tokens) so retrieval behaviour can be
  asserted without network calls or API-quota spend.

The chat/LLM provider lives behind an analogous seam in this module:
:func:`build_chat_model` returns a LangChain ``BaseChatModel`` (``ChatOpenAI`` in
production, ``FakeListChatModel`` offline), so swapping chat provider touches one
factory.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol, TypeVar, runtime_checkable

from app.core.exceptions import ProviderError

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

    from app.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_T = TypeVar("_T")

# The stub keys on content words only; hashing ubiquitous function words would
# create spurious similarity between unrelated texts. This keeps the test double
# a reasonable proxy for content-overlap similarity.
_STUB_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "to",
        "my",
        "i",
        "do",
        "how",
        "can",
        "is",
        "it",
        "of",
        "for",
        "and",
        "or",
        "in",
        "on",
        "me",
        "you",
        "your",
        "what",
        "if",
        "with",
        "this",
        "that",
        "get",
        "am",
        "are",
        "be",
    }
)


@runtime_checkable
class Embedder(Protocol):
    """Turns text into vectors. The unit of pluggability for embeddings."""

    @property
    def dimensions(self) -> int:
        """Dimensionality of the vectors this embedder produces."""
        ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents (knowledge-base entries)."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single user query."""
        ...


class StubEmbedder:
    """Deterministic offline embedder using the hashing trick.

    Tokens are hashed into a fixed-width vector with signed buckets, then the
    vector is L2-normalised. Texts sharing tokens therefore have higher cosine
    similarity, which is enough to exercise the retrieval and routing logic in
    tests without any external dependency. It is *not* semantic — it is a test
    double, and is never selected in production.
    """

    def __init__(self, dimensions: int = 1024) -> None:
        # A wide vector keeps hash collisions (hence spurious similarity between
        # unrelated texts) low enough for reliable, deterministic tests.
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dimensions
        for token in _TOKEN_RE.findall(text.lower()):
            if token in _STUB_STOPWORDS:
                continue
            digest = int.from_bytes(hashlib.md5(token.encode()).digest()[:8], "big")
            index = digest % self._dimensions
            sign = 1.0 if (digest // self._dimensions) % 2 else -1.0
            vec[index] += sign
        norm = math.sqrt(sum(component * component for component in vec))
        if norm == 0.0:
            return vec
        return [component / norm for component in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class OpenAIEmbedder:
    """Production embedder backed by ``langchain-openai``.

    ``langchain-openai`` is imported lazily so that importing this module (and
    running the offline test suite) never requires the package or an API key.

    The configured dimensionality is passed through to the API (the
    ``text-embedding-3-*`` models support truncated output) and every returned
    vector is validated against it. Without that check a mismatch would surface
    much later as an opaque database error on insert, since the pgvector column
    width is fixed at ``EMBEDDING_DIMENSIONS``.
    """

    def __init__(self, model: str, api_key: str, dimensions: int) -> None:
        from langchain_openai import OpenAIEmbeddings

        self._dimensions = dimensions
        self._client = OpenAIEmbeddings(model=model, openai_api_key=api_key, dimensions=dimensions)

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _check(self, vectors: list[list[float]]) -> list[list[float]]:
        for vector in vectors:
            if len(vector) != self._dimensions:
                raise ProviderError(
                    f"Embedding provider returned a {len(vector)}-dimensional "
                    f"vector; expected {self._dimensions}. Check EMBEDDING_MODEL "
                    f"and EMBEDDING_DIMENSIONS."
                )
        return vectors

    @staticmethod
    def _call(operation: Callable[[], _T]) -> _T:
        """Run an embedding API call, translating failures into ProviderError.

        This mirrors the chat-model boundary in the router: authentication
        errors, rate limits, timeouts and outages must surface as an upstream
        problem (502), not as an unhandled defect (500).
        """
        try:
            return operation()
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"Embedding request failed: {exc}") from exc

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._check(self._call(lambda: self._client.embed_documents(texts)))

    def embed_query(self, text: str) -> list[float]:
        return self._check([self._call(lambda: self._client.embed_query(text))])[0]


def build_embedder(settings: Settings) -> Embedder:
    """Construct the embedder selected by configuration."""
    if settings.embedding_backend == "stub":
        # Respects the configured dimensionality like the real embedder, so the
        # selected backend never silently disagrees with the pgvector column.
        return StubEmbedder(settings.embedding_dimensions)
    return OpenAIEmbedder(
        model=settings.embedding_model,
        api_key=settings.openai_api_key.get_secret_value(),
        dimensions=settings.embedding_dimensions,
    )


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Construct the chat model selected by configuration.

    The LangChain ``BaseChatModel`` interface *is* the provider-swap seam: the
    router composes it into chains, so changing provider means changing this
    factory alone. Tests use LangChain's own ``FakeListChatModel`` rather than a
    bespoke stub.
    """
    if settings.chat_backend == "fake":
        from langchain_core.language_models.fake_chat_models import FakeListChatModel

        # A harmless default; router tests inject their own scripted responses.
        return FakeListChatModel(responses=["OUT_OF_SCOPE"])

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.chat_model,
        openai_api_key=settings.openai_api_key.get_secret_value(),
        temperature=settings.llm_temperature,
    )
