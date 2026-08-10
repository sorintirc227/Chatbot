"""The semantic router.

This is the decision layer between a question arriving and an answer leaving. It
routes each question to one of three destinations along two orthogonal axes:

* **Retrieval confidence** (a deterministic threshold on cosine similarity):
  is there a good local match?
* **Scope** (an LLM classifier — the "agentic" part): is the question even an
  in-domain support question?

The two axes select among three handlers:

* ``local``    — confident match: rephrase the retrieved answer, grounded strictly
  in that answer (or return it verbatim when personalization is disabled).
* ``openai``   — in-domain but no confident match: answer generally via the LLM.
* ``refused``  — out of domain, or a blocked injection attempt: return the fixed
  compliance message.

Guardrails are layered around the routing:

1. **Input scan** (deterministic): blatant injection markers short-circuit to a
   refusal before any embedding or LLM call.
2. **Grounded relevance check**: on a confident match the grounded answerer may
   emit a sentinel meaning "the context does not actually answer this"; the
   router then *demotes* the match and re-routes, rather than fabricating.
3. **Output validation** (deterministic): empty or instruction-leaking model
   output is rejected.

The terminal three-way choice is a LangChain ``RunnableBranch`` so new rules slot
in declaratively. The scope gate and the grounded call are evaluated only when
needed, so confident, relevant local hits pay for exactly one LLM call.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableBranch, RunnableLambda

from app.core.exceptions import InvalidModelOutputError, ProviderError
from app.core.guardrails import is_no_answer, scan_input, validate_output
from app.core.prompts import (
    COMPLIANCE_MESSAGE,
    FALLBACK_SYSTEM_PROMPT,
    GROUNDED_SYSTEM_PROMPT,
    SCOPE_SYSTEM_PROMPT,
)

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

    from app.config import Settings
    from app.core.providers import Embedder
    from app.core.retrieval import VectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RouterState:
    """Everything the terminal branch needs to answer, computed up front."""

    question: str
    best_question: str | None
    score: float
    is_confident: bool
    in_scope: bool
    grounded_answer: str | None


@dataclass(frozen=True)
class RouterResult:
    """The routed answer and its provenance."""

    source: str
    matched_question: str | None
    answer: str | None
    score: float | None


def _invoke_chain(chain: Runnable[dict[str, str], str], payload: dict[str, str]) -> str:
    """Invoke an LLM chain, translating upstream failures into ProviderError."""
    try:
        return chain.invoke(payload)
    except Exception as exc:  # network, auth, rate limit, provider outage
        raise ProviderError(str(exc)) from exc


def classify_scope(chat_model: BaseChatModel, question: str) -> bool:
    """Return whether ``question`` is an in-domain support question.

    The verdict is matched by strict equality after normalising surrounding
    whitespace and punctuation. Substring matching would fail *open*: a reply
    such as "this is not IN_SCOPE" contains the token while meaning the
    opposite. Anything that is not exactly ``IN_SCOPE`` — including verbose,
    hedged, or malformed replies — is treated as out of scope, which is the
    safe default for a gate that guards the fallback path.
    """
    prompt = ChatPromptTemplate.from_messages(
        [("system", SCOPE_SYSTEM_PROMPT), ("human", "{question}")]
    )
    chain = prompt | chat_model | StrOutputParser()
    verdict = _invoke_chain(chain, {"question": question})
    normalised = verdict.strip().strip(".!\"'`").upper()
    if normalised != "IN_SCOPE":
        logger.debug("Scope gate verdict %r -> out of scope", verdict)
    return normalised == "IN_SCOPE"


def _grounded_answer(chat_model: BaseChatModel, question: str, context: str) -> str:
    prompt = ChatPromptTemplate.from_messages(
        [("system", GROUNDED_SYSTEM_PROMPT), ("human", "{question}")]
    )
    chain = prompt | chat_model | StrOutputParser()
    return validate_output(_invoke_chain(chain, {"question": question, "context": context}))


def _fallback_answer(chat_model: BaseChatModel, question: str) -> str:
    prompt = ChatPromptTemplate.from_messages(
        [("system", FALLBACK_SYSTEM_PROMPT), ("human", "{question}")]
    )
    chain = prompt | chat_model | StrOutputParser()
    return validate_output(_invoke_chain(chain, {"question": question}))


def _build_branch(
    chat_model: BaseChatModel,
) -> Runnable[RouterState, RouterResult]:
    """Compose the three-way terminal dispatch as a RunnableBranch.

    Handlers are pure w.r.t. routing: the confident/relevant local answer is
    precomputed (its relevance outcome affects routing), whereas the fallback
    answer is produced lazily here since its content does not affect routing.
    """

    def local(state: RouterState) -> RouterResult:
        return RouterResult("local", state.best_question, state.grounded_answer, state.score)

    def fallback(state: RouterState) -> RouterResult:
        answer = _fallback_answer(chat_model, state.question)
        return RouterResult("openai", "N/A", answer, state.score)

    def refuse(state: RouterState) -> RouterResult:
        return RouterResult("refused", None, COMPLIANCE_MESSAGE, state.score)

    return RunnableBranch(
        (lambda state: state.is_confident, RunnableLambda(local)),
        (lambda state: state.in_scope, RunnableLambda(fallback)),
        RunnableLambda(refuse),
    )


class AnswerService:
    """Orchestrates guardrails, retrieval, the scope gate, and branch dispatch."""

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        chat_model: BaseChatModel,
        settings: Settings,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._chat_model = chat_model
        self._settings = settings
        self._branch = _build_branch(chat_model)

    def answer(self, question: str) -> RouterResult:
        # Layer 1: block blatant injection before spending any embedding/LLM call.
        fired = scan_input(question)
        if fired:
            logger.warning("Input guard blocked request; markers=%s", fired)
            return RouterResult("refused", None, COMPLIANCE_MESSAGE, None)

        embedding = self._embedder.embed_query(question)
        hits = self._store.search(embedding, self._settings.top_k)
        best = hits[0] if hits else None
        score = best.score if best is not None else 0.0
        is_confident = best is not None and score >= self._settings.similarity_threshold

        grounded_answer: str | None = None
        if best is not None and is_confident:
            if self._settings.personalize_local_answers:
                try:
                    candidate = _grounded_answer(self._chat_model, question, best.answer)
                except (ProviderError, InvalidModelOutputError):
                    # Graceful degradation: we already hold a correct, confidently
                    # retrieved answer. A failure to *rephrase* it must not cost the
                    # user the answer, so fall back to the stored text — equivalent
                    # to serving this request with personalization disabled.
                    #
                    # Narrow on purpose: every upstream failure inside
                    # _grounded_answer is already normalised to ProviderError (or
                    # InvalidModelOutputError for bad output), so catching those two
                    # covers the real degradation cases while letting a defect in our
                    # own code surface as a 500 instead of hiding behind a stored
                    # answer.
                    logger.warning(
                        "Personalization failed for a confident match; "
                        "serving the stored answer verbatim.",
                        exc_info=True,
                    )
                    grounded_answer = best.answer
                else:
                    # Layer 2: relevance check. A keyword-only match yields the
                    # sentinel; demote it and re-route instead of fabricating.
                    if is_no_answer(candidate):
                        logger.info("Relevance check failed; demoting local match.")
                        is_confident = False
                    else:
                        grounded_answer = candidate
            else:
                grounded_answer = best.answer  # verbatim; no LLM relevance gate

        # Scope is consulted only when there is no confident, relevant match.
        in_scope = is_confident or classify_scope(self._chat_model, question)

        state = RouterState(
            question=question,
            best_question=best.question if best is not None else None,
            score=score,
            is_confident=is_confident,
            in_scope=in_scope,
            grounded_answer=grounded_answer,
        )
        return self._branch.invoke(state)
