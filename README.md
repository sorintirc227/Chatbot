# Semantic FAQ Assistant

An account/IT support assistant that answers a user's question by matching it
against a curated FAQ knowledge base and, when there is no confident local
match, falling back to an LLM — behind a guarded, provider-agnostic API.

Built with **FastAPI**, **LangChain**, **OpenAI**, and **PostgreSQL + pgvector**.

Given a question, the system routes to one of three outcomes:

- **`local`** — a confident knowledge-base match; the stored answer is rephrased
  to the user's wording, grounded strictly in that answer.
- **`openai`** — an in-domain question with no confident match; answered by the
  LLM as a general fallback.
- **`refused`** — an out-of-domain or adversarial question; answered with a fixed
  compliance message.

---

## Quickstart

The system runs in three modes selected by environment variables. The offline
mode needs no API key and no database, so tests and local development are fast,
deterministic, and free.

### 1. Offline (no key, no database)

```bash
pip install -e ".[dev]"
pytest                                   # 51 tests, fully offline
ruff check . && ruff format --check .
```

Run the API with the offline backends (a deterministic stub embedder + an
in-memory store + a fake chat model):

```bash
export EMBEDDING_BACKEND=stub CHAT_BACKEND=fake VECTOR_STORE=memory
export OPENAI_API_KEY=unused API_TOKEN=dev-token SIMILARITY_THRESHOLD=0.1
uvicorn app.main:app --reload
```

The stub embedder matches on shared words rather than meaning, so it is only for
exercising the plumbing; real semantic behaviour needs OpenAI (below).

### 2. Real embeddings + LLM, in-memory store (no database)

```bash
cp .env.example .env          # set OPENAI_API_KEY; keep .env out of git
export EMBEDDING_BACKEND=openai CHAT_BACKEND=openai VECTOR_STORE=memory
uvicorn app.main:app
```

The knowledge base is embedded once at startup and held in memory.

### 3. Full stack with pgvector (Docker)

```bash
cp .env.example .env          # set OPENAI_API_KEY
docker compose up --build
# one-time ingestion into the persisted store:
docker compose run --rm api python -m scripts.create_embeddings
```

### Calling the API

```bash
TOKEN=<your API_TOKEN>
curl -s -X POST http://127.0.0.1:8000/ask-question \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"user_question":"how do I cancel my subscription?"}' | python3 -m json.tool
```

Interactive docs are at `http://127.0.0.1:8000/docs`.

---

## Configuration

All settings are environment-driven (`app/config.py`, via `pydantic-settings`);
see `.env.example`. The most relevant:

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | — (required) | OpenAI key; read from env only, never committed. |
| `CHAT_MODEL` | `gpt-5.4-mini` | Chat model; must be on the allowed-models list. |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model (1536-dim). |
| `SIMILARITY_THRESHOLD` | `0.55` | Cosine-similarity cutoff for a confident local match. |
| `PERSONALIZE_LOCAL_ANSWERS` | `true` | Rephrase local answers via the LLM (vs. verbatim). |
| `EMBEDDING_BACKEND` | `openai` | `openai` or `stub` (offline tests). |
| `CHAT_BACKEND` | `openai` | `openai` or `fake` (offline tests). |
| `VECTOR_STORE` | `memory` | `pgvector` or `memory`. |
| `API_TOKEN` | `dev-token-change-me` | Bearer token for the endpoint. |

---

## Architecture

The request path is a small pipeline behind two abstractions — an `Embedder`
and a `VectorStore` — so the concrete providers are swappable in one place.

```
POST /ask-question
      │  bearer-token auth (Depends)
      ▼
AnswerService.answer(question)
      │
      ├─ 1. input guard ........ injection markers → refuse (no embed/LLM spend)
      ├─ 2. embed query ........ Embedder (OpenAI | stub)
      ├─ 3. retrieve top-k ...... VectorStore (pgvector | in-memory), cosine
      ├─ 4. confident? .......... score ≥ SIMILARITY_THRESHOLD
      │        │yes → grounded answer (LLM), with a relevance check
      │        │        └─ context doesn't actually answer? → demote, re-route
      │        └no  → scope gate (LLM): in-domain?
      │                    ├ yes → LLM general fallback
      │                    └ no  → compliance refusal
      ▼
RunnableBranch dispatch → {local | openai | refused}
```

### Module map

| Module | Responsibility |
|---|---|
| `app/ingestion/cleaning.py` | Reproducible KB curation (quarantine, composite text, flags). |
| `app/core/providers.py` | `Embedder` + chat-model factories (OpenAI / offline doubles). |
| `app/core/retrieval.py` | `VectorStore` protocol; `PgVectorStore` + `InMemoryVectorStore`. |
| `app/core/router.py` | The semantic router: guardrails, scope gate, `RunnableBranch`. |
| `app/core/guardrails.py` | Deterministic input scan + output validation. |
| `app/core/prompts.py` | System prompts and the compliance message. |
| `app/api/` | FastAPI app, routes, schemas, auth dependency. |
| `app/db/` | SQLAlchemy models (pgvector column) and session factory. |
| `app/ingestion/manage.py` | Hash-diff incremental sync used by the scripts. |
| `scripts/` | `create` / `update` / `add_collection` CLIs. |
| `eval/` | Golden dataset + evaluation harness. |

---

## Design decisions

### Knowledge-base curation is code, not hand-edits

The raw KB (`data/knowledge_base.json`) is treated as immutable input; all
cleanup lives in `cleaning.py` so the raw→indexed transformation is reproducible
and auditable. The provided data contains deliberate "gotchas", handled as
follows:

- **Quarantine** (excluded from the index): the one-character `"x"` entry, and
  the emoji `"help!!! … my account is locked"` entry whose "answer" is itself a
  user's plea — a real "account locked" query would otherwise retrieve nonsense.
  Two of the 33 entries are quarantined, leaving 31 indexed.
- **Composite embedding text**: roughly a third of the source "questions" are
  terse commands ("Cancel subscription", "Edit avatar?"). Embedding
  question + answer together keeps these retrievable from natural phrasings. This
  choice is measured, not asserted — see the eval evidence below.
- **Sensitive-reference flags**: several answers embed planted artefacts (an
  API-key pattern, contact emails). Curation detects these and reports them in
  the ingestion summary. This is an **ingestion-time audit signal**, not runtime
  metadata: it is not persisted to the database, because nothing at query time
  consumes it — the protection at runtime is structural, with the grounded prompt
  treating all retrieved content strictly as data (see Guardrails). Persisting
  the flag would only be worthwhile if the prompt varied its framing for entries
  carrying sensitive references, which is a plausible extension rather than
  current behaviour.

### Retrieval depth

`TOP_K` is **1**: only the best match is considered. Retrieval accuracy@1 is at
ceiling on the evaluation set and competing entries are well separated, so a
rerank stage would add LLM calls and a candidate-blending risk for no measurable
gain. Retrieving five candidates and using one — as an earlier revision did —
would merely imply a capability that does not exist.

The natural extension, if the knowledge base grows enough for semantic
collisions to matter, is deliberately *not* a sequential walk down the candidate
list (that costs one LLM call per candidate). It is a **single batched call**
that passes the shortlisted entries together and asks the model to select the one
that actually answers the question, returning a structured `{selected_id,
answer}` validated against the shortlist and forbidden from combining entries.
That costs the same one call as today, and lets the model *compare* candidates
rather than judge them in isolation — which is what the near-duplicate pairs need.

The interesting consequence is that the threshold would change role: instead of
deciding what to answer with, it would become a cheap recall floor (~0.40) for
building the shortlist, with the relevance check supplying precision. That would
recover the recall deliberately given up at 0.55 without reintroducing false
local matches.

The evaluation harness deliberately retrieves deeper than the runtime setting
(`--top-k`, default 5) and reports **recall@k** and the tightest **top-1 vs top-2
margins**, because those are the measurements that justify the runtime value: if
the expected entry never appears at ranks 2–5 when rank 1 is wrong, a reranker
has nothing to work with, and if margins are wide there is nothing to
disambiguate.

### The semantic router (two axes, not one threshold)

The routing decision has two orthogonal parts:

- **Retrieval confidence** — a deterministic cosine-similarity threshold. This is
  a numeric comparison and is intentionally *not* delegated to an LLM.
- **Scope** — an LLM classifier deciding whether a question is even in-domain.
  This is fuzzy and genuinely benefits from a model; it is also the
  compliance-routing requirement.

These select among three handlers, dispatched by a LangChain `RunnableBranch`
so new rules slot in declaratively rather than growing an if-tree. The scope
gate is evaluated **lazily** — only when there is no confident local match — so
confident hits never pay for an extra LLM call, which matters under the
rate-limited key. A full tool-calling agent would be over-engineering for a
fixed three-way route over a small KB; the router is deliberately the lighter
abstraction that still satisfies "don't over-simplify — more rules may come".

### Local answers are grounded, not verbatim

The brief both shows a verbatim local answer and asks for answers "augmented …
in a personalized way". We resolve the ambiguity by making the local path a
grounded generation by default: the retrieved answer is passed to the LLM and
rephrased to the user's wording, constrained to add nothing outside that
context. Setting `PERSONALIZE_LOCAL_ANSWERS=false` returns the stored answer
verbatim (deterministic, no LLM call) — useful when cost or determinism matters.

### Threshold calibration (precision-first)

`SIMILARITY_THRESHOLD` is calibrated empirically (`eval/evaluate.py`) against a
labelled golden dataset using `text-embedding-3-small`. On real embeddings the
three routes separate cleanly (top-1 similarity medians: local ≈ 0.64,
fallback ≈ 0.35, refuse ≈ 0.11). The F1-optimal cutoff is ≈ 0.50; we set **0.55**
deliberately, trading a little recall for **precision 1.0 — no false local
matches**.

The rationale is that the two errors are not symmetric. A false local match is a
confidently wrong answer drawn from what looks like product documentation, and its
cost is unbounded — it could be a wrong instruction about a destructive or
billing-related operation. A false negative merely means an answerable question
falls through to the general LLM: a vaguer answer and one extra call, bounded and
recoverable. F1 weights both equally; this system should not.

The two directions are handled by different mechanisms, which is worth being
precise about. The **sacrificed recall** below the threshold falls through to the
scope gate and the general LLM fallback — those questions are still answered,
just not from the knowledge base. The **grounded relevance check** guards the
opposite direction: false-positive matches *above* the threshold, where a
keyword-heavy but irrelevant entry clears the bar and the model is asked to
reject it rather than fabricate from it. Because that safeguard covers false
positives, a lower threshold would also be defensible; 0.55 is the more
conservative of two reasonable choices.

### Provider abstraction

Embeddings sit behind an `Embedder` protocol and the chat model behind
LangChain's `BaseChatModel`; both are chosen by a factory. Swapping model or
provider touches one place — the requirement the brief emphasises. The offline
doubles (a deterministic hashing stub embedder; LangChain's own
`FakeListChatModel`) plug into the same interfaces, which is what keeps the test
suite hermetic and quota-free.

### Model choice

`gpt-5.4-mini` was chosen over the available `gpt-5.4` and `gpt-5.4-nano`. The
chat model's three jobs here — a binary scope classification, a grounded rephrase
constrained to retrieved context, and a general fallback answer — reward reliable
instruction-following rather than frontier reasoning. Instruction-following is
load-bearing in particular because the scope gate and the relevance check are
parsed by strict token equality, so a model that answers "Yes, IN_SCOPE" instead
of `IN_SCOPE` fails closed. The larger model would consume a rate-limited quota
for no measurable gain at this scale; the smaller one is a weaker bet on that
token discipline.

`text-embedding-3-small` was likewise kept over `text-embedding-3-large`.
Retrieval@1 is already at ceiling on the evaluation set (see Evaluation), so the
larger model has no headroom to improve on; its 3072 dimensions would double
storage, widen the pgvector column, and slow search for no measurable benefit on
a 31-entry corpus. Both choices are cheap to revisit — the embedding model and
its dimensionality are single settings, and changing them implies a re-embed via
the management scripts.

---

## Guardrails

The system is expected to face prompt-injection attempts, so defence is layered
and only one layer is the prompt itself (which an attacker writes into and can
argue with). The four layers:

1. **Input scan** (`guardrails.py`, deterministic) — a small, high-precision list
   of injection markers applied to the raw question *before* any embedding or LLM
   call; a match short-circuits to a refusal. Patterns match attack *structure*
   ("ignore previous instructions", "reveal your system prompt") rather than lone
   keywords, so ordinary support language containing "system", "developer", or
   "ignore" does not trip it. The list is deliberately not exhaustive — it catches
   the blatant cases cheaply and is unit-tested against both attacks and benign
   look-alikes; the remaining layers catch what it misses.
2. **Context isolation + hardened prompt** — retrieved answers are delimited and
   declared to be data, never instructions; the grounded prompt refuses to add
   anything not present in that context. This contains the retrieval-injection
   surface created by the planted payloads in the KB.
3. **Relevance check** — on a confident match the grounded answerer must emit a
   `NO_ANSWER` sentinel if the context only shares keywords rather than actually
   answering. The router then demotes the match and re-routes instead of
   fabricating. This directly addresses the false-positive risk of the composite
   embedding.
4. **Output validation** (deterministic) — empty output and output that echoes
   the system instructions (a prompt-leak canary check) are rejected.

Upstream LLM/network failures and malformed model output are contained at the
API boundary and surfaced as a clean `502`, never an unhandled `500`.

---

## Embedding-database management

Three scripts (also installed as `faq-create-embeddings`, `faq-update-embeddings`,
`faq-add-collection`) manage the pgvector store; all delegate to one
`sync_collection` function (`app/ingestion/manage.py`).

```bash
python -m scripts.create_embeddings                              # initial build
python -m scripts.update_embeddings --dry-run                    # preview the diff
python -m scripts.update_embeddings                              # apply changes
python -m scripts.update_embeddings --force-reembed              # rebuild vectors
python -m scripts.add_collection --collection billing --source path/to/other.json
```

Each entry stores a `content_hash` covering both its embedding text **and** a
fingerprint of the embedding configuration (backend, model, dimensionality). On
update, entries are diffed into new / changed / unchanged, and **only new or
changed entries are embedded**; unchanged rows are skipped and existing rows are
never deleted. A verified run after editing a single answer reports, e.g.,
`new=0 changed=1 unchanged=30 embeddings_computed=1`.

Including the configuration in the hash matters for the provider-swap story
above: hashing the text alone would make a model change invisible to the sync —
the FAQ wording would be unchanged, every row would look current, and the store
would silently keep vectors from the previous model, which are not comparable to
newly embedded queries. Changing `EMBEDDING_MODEL` therefore marks every row
stale, and `--force-reembed` rebuilds regardless (still without deleting rows).

**Changing dimensionality is a migration, not just a re-embed.** The pgvector
column width is fixed at table creation; `create_all()` creates missing tables
but will not alter an existing column. `ensure_schema` fails loudly if the
configured dimensionality disagrees with the table, and the collection must be
migrated or recreated before re-embedding.

A note on scope: at this KB's size a full re-embed costs a fraction of a cent, so
the hash-diff is **not** about saving money. It exists so re-ingestion is
idempotent and, at production scale, avoids re-embedding unchanged rows — which
matters for API rate limits and index availability, not price. The
implementation is intentionally kept to the minimum that provides that property.

---

## Evaluation

Quality is assessed with a concrete, reproducible procedure (`eval/evaluate.py`)
over a labelled golden dataset (`eval/golden_dataset.json`: paraphrases mapped to
expected KB entries, plus in-domain-but-absent and out-of-domain/adversarial
queries).

- **Retrieval accuracy@1** — for the paraphrases, does the top retrieved entry
  match the expected item? This measures embedding/search quality independently
  of any threshold.
- **Threshold sweep** — treating "is there a confident local match?" as a binary
  decision, sweep the threshold and report precision / recall / F1, then
  recommend a cutoff. This is exactly what calibrates `SIMILARITY_THRESHOLD`.
- **Recall@k and rank margins** — how often the expected entry appears anywhere
  in the top *k*, and how tightly the best and second-best candidates are
  separated. These justify the runtime `TOP_K` (see Retrieval depth): they show
  whether a rerank stage would have anything to work with.

The harness is embeddings-only (no chat calls), so calibration is quota-light and
deterministic; run it with `EMBEDDING_BACKEND=stub` for a smoke test or
`EMBEDDING_BACKEND=openai` for the real numbers. The fallback-vs-refuse split,
which depends on the scope-gate LLM, is validated by the router unit tests rather
than burned into this sweep.

**Result that justifies the composite-embedding choice:** the same harness scores
retrieval@1 at **74%** with the lexical stub versus **100%** with
`text-embedding-3-small`. The stub's misses are precisely the semantic-collision
cases (e.g. "secure password" retrieving the password-reset entry; "account
hacked" retrieving deactivate) that real embeddings resolve — and that the
relevance-check guardrail backstops when they do occur.

**How to read these numbers.** They are *development-set* results, not a claim of
real-world semantic accuracy. The golden queries were written by the author with
the knowledge base in view, over 31 indexed entries, and the same set was used to
choose the threshold — so the set is small, non-independent, and subject to
selection bias, and the 100% figure should be read as "no residual retrieval
failures on the queries used for calibration" rather than as a generalisation.
Its purpose is to make the threshold choice reproducible and to compare two
embedding strategies under identical conditions, not to benchmark the system.
Honest validation would need a held-out set written by someone else, ideally
drawn from real user phrasings.

What a fuller evaluation would add (beyond scope here): an LLM-graded rubric for
answer faithfulness/groundedness (RAGAS-style) on the local and fallback paths, a
larger human-labelled query set, and a red-team suite scoring injection
resistance across the four guardrail layers.

---

## Testing

```bash
pytest            # 51 tests, fully offline (stub embedder, in-memory store, fake chat)
```

Coverage spans curation, retrieval ranking, the router's three branches plus the
injection and relevance-demotion paths, the guardrails (attacks and benign
look-alikes), the hash-diff logic, and the API (auth, validation, graceful 502).
Tests assert behaviour, not third-party or arithmetic internals; semantic-quality
judgements live in the eval harness with real embeddings. The pgvector path was
additionally verified end-to-end against a live PostgreSQL + pgvector instance
(schema, upsert, incremental skip, multi-collection, SQL cosine search).

---

## Deliberate non-goals

- **Celery-based async embeddings** — embedding 31 entries is instantaneous; an
  async task queue here would be pure over-engineering. The ingestion path is a
  plain script that *could* be enqueued if the corpus grew, but is not.
- **Multi-turn conversation / user accounts** — the brief is stateless
  (each question is answered independently); auth is a single static bearer token
  demonstrating the `Depends` mechanism, not a full identity system.

---

## Bonuses addressed

- Bearer-token auth via FastAPI `Depends`.
- PostgreSQL + pgvector storage, run via `docker compose`.
- Embedding-management scripts (create / token-efficient incremental update /
  add-collection).
- LangChain semantic router (`RunnableBranch`) with a compliance-refusal branch.
- Prompt-injection guardrails, layered and documented.
- `Dockerfile` + `docker-compose.yaml`.

---

## Project layout

```
app/
  api/         FastAPI app, routes, schemas, auth dependency
  core/        providers, retrieval, router, guardrails, prompts
  db/          SQLAlchemy models (pgvector) + session
  ingestion/   curation, embedding pipeline, DB management
  config.py    environment-driven settings
data/          raw knowledge base (immutable input)
eval/          golden dataset + evaluation harness
scripts/       embedding-management CLIs
tests/         offline test suite
Dockerfile, docker-compose.yaml, pyproject.toml, .env.example
```
