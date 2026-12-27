# Multi-Portal Documentation Chatbot (Scout): Complete System Architecture & Flow
### (THIS IS AN AGENTIC RAG SYSTEM)

A documentation assistant that answers questions **only** from your Docusaurus (`.md` / `.mdx`) docs. It serves three strictly isolated portals (`public`, `client`, `admin`), each with its own FAISS + BM25 index, access key and chat sessions. A FastAPI backend does the retrieval and answer generation (Gemini with tool calling), and a React widget ("Scout") provides the chat UI.

![Scout expanded view with chat history and a cited answer](assets/chat-expanded-view.png)

*Scout in expanded view: chat history on the left, a grounded answer with source chips on the right.*

## How It Works

Docs are indexed for each portal (left), and each question is answered from that index (right).

<pre style="white-space: pre; overflow-x: auto; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, 'Liberation Mono', 'Courier New', monospace; font-size: 12px; line-height: 1.2;">
+----------------------------------------------+            +------------------------------------------------------------------+
| docusaurus/docs/{portal}/                    |            | CLIENT: React widget (Scout)                                     |
| *.md | *.mdx  (public/client/admin)          |            | POST /api/v1/chat/stream                                         |
|                                              |            | Header: X-Portal-Key                                             |
| Triggered by: startup (AUTO_SYNC),           |            | Body: question, portal_id, session_id                            |
| POST /api/v1/sync, or ingest.py              |            +------------------------------------------------------------------+
+----------------------------------------------+                                              |
                        |                                                                     v
                        v                                   +------------------------------------------------------------------+
+----------------------------------------------+            |                         USER QUERY FLOW                          |
|          DOC SYNC FLOW (per portal)          |            +------------------------------------------------------------------+
+----------------------------------------------+            | 1. Rate limit (per IP, sliding window)                           |
| 1. Load .md/.mdx + YAML frontmatter          |            |      |---&gt; [Exceeded] -&gt; 429                                     |
| 2. Split by ## / ### headings                |            | 2. Portal auth: portal_id allowlist + X-Portal-Key               |
|    (code, Mermaid, tables never cut)         |            |      |---&gt; [Bad portal] -&gt; 400   [Bad key] -&gt; 403                |
| 3. Pack into chunks (CHUNK_WORDS=160)        |            | 3. Pydantic validation: empty / &gt; 300 words                      |
| 4. SHA-256 hash vs manifest                  |            |      |---&gt; [Fail] -&gt; 422                                         |
|    |---&gt; added / updated / removed           |            | 4. PII masking (SSN, email, phone, UEI, CAGE, NAICS)             |
|    |---&gt; unchanged: skipped                  |            | 5. Query normalization (expand chat shorthand)                   |
| 5. Embed chunks                              |            | 6. Small-talk shortcut?  -&gt; instant reply, no LLM                |
|    (BAAI/bge-small-en-v1.5)                  |            | 7. Token budget: summary + exact values + recent                 |
| 6. Update FAISS IndexFlatL2 + BM25           |            |    history + new message                                         |
| 7. Save faiss.index, chunks.json,            |            |      |---&gt; [Message too long] -&gt; 413                             |
|    .index-manifest.json                      |            +------------------------------------------------------------------+
| 8. Rebuild starter questions (LLM)           |                                              |
|    only if the docs changed                  |                                              v
+----------------------------------------------+            +------------------------------------------------------------------+
                        |                                   |          AGENT DECISION TREE (Gemini + function tools)           |
                        |                                   +------------------------------------------------------------------+
                        |                                   | |---&gt; [Greeting / small talk]                                    |
                        |                                   | |     Mode: "direct" | Sources: [] | 0 tokens                    |
                        |                                   | |                                                                |
                        |                                   | |---&gt; [Follow-up / ambiguous question]                           |
                        |                                   | |     Calls: reformulate_question_from_history()                 |
                        |                                   | |     Then:  search_knowledge_base(query)                        |
                        |                                   | |                                                                |
                        |                                   | +---&gt; [Standalone question]                                      |
                        |                                   |       Calls: search_knowledge_base(query)                        |
                        |                                   +------------------------------------------------------------------+
                        |                                                                     |
                        |                                                                     v
                        v                                   +------------------------------------------------------------------+
+----------------------------------------------+            |                  HYBRID SEARCH & RELEVANCE GATE                  |
|              PER-PORTAL INDEXES              |            +------------------------------------------------------------------+
+----------------------------------------------+            | 1. Dense search: FAISS top-N candidates                          |
| data/indexes/{portal}/                       |            | 2. Keyword search: BM25 top-N candidates                         |
|   faiss.index                                |            | 3. Reciprocal Rank Fusion -&gt; top-K (K = 4)                       |
|   chunks.json                                | ---------&gt; | 4. Gate: distance &lt;= REFUSAL_DISTANCE                            |
|   .index-manifest.json                       |            |          OR bm25 &gt;= BM25_MIN_SCORE                               |
|   suggestions.json                           |            |    |                                                             |
|                                              |            |    |-&gt; [Nothing passes] retry (max 3):                           |
| Separate index + key + sessions              |            |    |     original -&gt; + last topic -&gt; keywords only               |
| for public, client and admin                 |            |    |     Still nothing:                                          |
+----------------------------------------------+            |    |     Mode: "refusal" | Sources: []                           |
                                                            |    |     "I do not know based on the current                     |
                                                            |    |      portal's documentation."                               |
                                                            |    |                                                             |
                                                            |    +-&gt; [Chunks pass] tagged S1, S2...                            |
                                                            |          Mode: "rag" | answer grounded in them                   |
                                                            +------------------------------------------------------------------+
                                                                                              |
                                                                                              v
                                                            +------------------------------------------------------------------+
                                                            |                    RESPONSE & SESSION UPDATE                     |
                                                            +------------------------------------------------------------------+
                                                            | 1. Parse trailing [[sources: S1, S3]];                           |
                                                            |    server builds the citations (title, section, URL)             |
                                                            | 2. Fallback model on error / timeout                             |
                                                            |    (all models fail -&gt; friendly refusal)                         |
                                                            | 3. Save PII-masked turn to sessions.json                         |
                                                            | 4. Background task folds old messages into a                     |
                                                            |    rolling summary                                               |
                                                            | 5. SSE events: status... -&gt; answer -&gt; done                       |
                                                            +------------------------------------------------------------------+
</pre>

---

## 1. Project Layout

```
chatbot-mdgen/
├── backend/                      # FastAPI + retrieval + LLM agent
│   ├── app/
│   │   ├── main.py               # API routes, chat orchestration (run_chat), lifespan startup sync
│   │   ├── config.py             # Central settings loaded from .env
│   │   ├── schemas.py            # Pydantic request/response models
│   │   ├── llm/                  # LLM abstraction + Gemini client
│   │   ├── retrieval/            # Loader, chunker, embedder, FAISS/BM25 store, URL builder
│   │   ├── chat/                 # Context budget, sessions, starter questions, small talk
│   │   └── core/                 # Auth, PII masking, rate limiter, logger
│   ├── tests/                    # unittest suites (context budget, docs loader, sources)
│   ├── ingest.py                 # CLI for manual/incremental indexing
│   ├── requirements.txt
│   └── .env.example
├── frontend/                     # React 19 + Vite chat widget
│   ├── src/components/ScoutWidget/   # Launcher, header, messages, input, history panel
│   ├── src/services/scoutApi.js      # Streaming API client
│   ├── src/portals.js                # Portal labels + fallback starter questions
│   └── .env.example
├── docusaurus/                   # Docusaurus 3 site: the docs the chatbot indexes (add docs/ and static/)
└── LICENSE
```

> The `docusaurus/` folder ships the site configuration (`docusaurus.config.js`, `sidebars.js`, theme code) but **not your content**: `docs/` and `static/` are git-ignored. Add them before indexing. The backend reads them from `../docusaurus` (configurable via `DOCUSAURUS_DIR`). `DOCS_PORTAL=user|client|admin` selects which portal the site builds.

---

## 2. Module Responsibilities & Architecture

Designed so that lower-level modules (`config`, `schemas`, `core`) never import the higher-level ones, which prevents circular imports.

### `config.py`
Single source of truth for every setting. Reads `backend/.env` once and exposes a `settings` object, so no other module calls `os.getenv()`.
* Relative paths (`./data`, `../docusaurus`) are resolved against `backend/`, not the directory you launch the server from.
* Defines `ALLOWED_PORTALS = ("client", "public", "admin")`, the per-portal keys, docs folders and citation base URLs.

### `schemas.py`
Pydantic v2 data contracts:
* **`ChatRequest`**: `question`, `portal_id`, optional `history`, `session_id` and `replace_turn_id`. A `field_validator` trims whitespace, rejects empty input and enforces a **300-word** limit. A second validator caps `history` at `MAX_HISTORY_TURNS * 2` messages. `session_id` must match `^[A-Za-z0-9_-]{6,64}$`.
* **`RetrievedSource`**: provenance per citation (`document`, `chunk_index`, `title`, `section`, `url`, `snippet`, `distance`, `bm25_score`, `rrf_score`, `retrieved_by`).
* **`ChatResponse`**: `answer`, `sources`, `mode` (`rag` / `direct` / `refusal`), token `usage`, `session_id`, `turn_id`, `attempts_used`, `model`, `pii_redacted`.
* **`SessionListItem` / `SessionDetail` / `TurnRecord` / `TokenUsage`**: models for the session endpoints.

### `retrieval/loader.py`
Markdown-aware MDX loader and chunker:
* Parses YAML frontmatter (`id`, `title`, `description`, `slug`).
* Splits documents by `##` / `###` headings and packs blocks into chunks of about `CHUNK_WORDS` words.
* Treats fenced code blocks, Mermaid diagrams and Markdown tables as **atomic blocks**, so they are never split in half.
* Strips imports, admonition markers and inline markup; computes a **SHA-256 content hash** per document for incremental sync.

### `retrieval/embedder.py`
`LocalEmbedder`: lazy-loaded `SentenceTransformer` (default `BAAI/bge-small-en-v1.5`) producing normalized embeddings. BGE models get the recommended query instruction prefix automatically.

### `retrieval/hybrid.py`
Dependency-free retrieval primitives:
* **`BM25Index`**: Okapi BM25 with a small tokenizer (lowercase, stop-word removal, conservative stemmer). Document ids are the same positions FAISS uses, so position `i` is the same chunk in both indexes.
* **`reciprocal_rank_fusion()`**: merges the FAISS and BM25 ranked lists using rank positions only (`weight / (k + rank)`, `k = 60`), so L2 distances and BM25 scores never need to be normalized against each other.
* Why both? Vector search handles meaning ("how do I sign in" ≈ "login steps"); BM25 handles exact tokens (field names, error codes, API paths).

### `retrieval/store.py`
* **`PortalStore`**: one isolated FAISS `IndexFlatL2` + BM25 index per portal, persisted under `data/indexes/<portal>/` as `faiss.index`, `chunks.json` and `.index-manifest.json`.
  * `sync_portal_docs()` compares each document's hash (and embedding model name) against the manifest and applies only the **added / updated / removed** documents. Changing `EMBEDDING_MODEL` triggers a re-embed automatically.
  * On load, if the FAISS vector count does not match the chunk count, the index is reset for a clean re-sync instead of serving inconsistent data.
  * `search()` runs dense + sparse retrieval and fuses them with RRF. `filter_relevant()` keeps a chunk if its L2 distance is `<= REFUSAL_DISTANCE` **or** its BM25 score is `>= BM25_MIN_SCORE`.
  * All index operations are guarded by a re-entrant lock.
* **`PortalRegistry`**: holds one `PortalStore` per portal and exposes `get_store()` and `sync_all()`.

### `retrieval/urls.py`
Maps a chunk's file path, frontmatter and section heading to a clickable Docusaurus URL (e.g. `/client-documentation/user-guide/home#page-features`). Respects frontmatter `slug` and `id`, and `index` files.

### `llm/base.py`
Abstract contracts (`BaseEmbedder`, `BaseVectorStore`, `BaseRetriever`, `BaseLLMClient`) so providers can be swapped without touching the API layer.

### `llm/client.py`
The agent. `GeminiLLMClient` (google-genai SDK) runs a tool-calling loop (max 4 tool rounds) with two tools:
* **`reformulate_question_from_history`**: rewrites an ambiguous follow-up ("Can I do that every day?") into a standalone query.
* **`search_knowledge_base`**: hybrid search with up to `MAX_SEARCH_ATTEMPTS` retries (original query, then query + last matched topic, then keywords only).

Other behavior:
* **Portal-scoped system prompt**: answer only from retrieved chunks, never invent URLs or reference other portals, reply with the exact refusal sentence when context is missing.
* **Server-built citations**: every retrieved chunk gets an id (`S1`, `S2`...). The model ends its answer with `[[sources: S1, S3]]`; the server strips that line and builds the real source list (title, section, URL), so the model can never fabricate a link.
* **Fallback model**: if `GEMINI_MODEL` errors or times out, `FALLBACK_MODEL` is tried automatically.
* Also provides exact token counting, rolling-summary generation and JSON generation for starter questions.

### `chat/context.py`
Token-budgeted conversation context. The **full** chat is always stored, but each request sends only a curated slice:
1. Rolling summary of older messages
2. Exact values the user gave (kept verbatim, not left to the summary)
3. Recent messages, newest to oldest until `HISTORY_BUDGET` is reached (the last `MIN_RECENT_MESSAGES` are always included)
4. The new question

Messages that fall out of the budget are folded into the summary by a **background task**, so users never wait for it. Oversized messages (over `MAX_INPUT_TOKENS`) are rejected with `413`. `validate_budget()` warns at startup if the configured numbers cannot fit the model's context window.

### `chat/sessions.py`
`SessionStore`: persistent chat sessions in `data/sessions/sessions.json`, namespaced by portal. Writes are atomic (temp file + `os.replace`), and a corrupt file is moved aside (`sessions.corrupt-<ts>.json`) rather than crashing the server.

### `chat/suggestions.py`
`SuggestionService`: after a sync changes a portal's docs, builds a digest of each page, asks the LLM for a short description plus starter questions in **one** request, then keeps only the questions the portal's own search can actually answer. Saved as `data/indexes/<portal>/suggestions.json`.

### `chat/utils.py`
LLM-free helpers: shorthand expansion (`plz`, `thx`, `ur`) that never touches paths or identifiers, exact-phrase small-talk replies (greetings, thanks, "what can you do"), and retry-query rewriting.

### `core/`
* **`security.py`**: `verify_portal_access()` checks the `portal_id` allowlist and compares `X-Portal-Key` with `hmac.compare_digest` (constant time). `verify_sync_key()` protects `/sync`.
* **`pii.py`**: regex masking of SSN, email, phone, UEI, CAGE code, NAICS code and labeled client names. Runs **before** logging, token counting, retrieval, LLM calls and storage.
* **`rate_limiter.py`**: in-memory per-IP sliding window. `X-Forwarded-For` is honored only when `TRUST_PROXY=true`.
* **`logger.py`**: structured logging, including per-request token budget breakdowns and PII-masked chat logs.

### Frontend (`frontend/`)
A floating chat widget built with React 19, Vite and `react-markdown` (+ GFM):
* Streams server-sent events from `/api/v1/chat/stream` and shows live status ("Searching documentation...", retry notices).
* Renders answers as Markdown with clickable source chips (built from `VITE_DOCS_BASE_URL` + the citation URL).
* Chat history panel; each conversation's id doubles as the backend `session_id`.
* **Stop button**: replaces Send while an answer loads. It aborts the request; the backend notices the dropped connection, cancels the Gemini call and saves nothing. The unanswered question leaves the history and its text returns to the input box.
* **Edit last question**: a pencil icon on the newest question. The request carries `replace_turn_id` (the `turn_id` returned with that answer). The server rebuilds the context from the chat as it was before that turn (messages, token total and exact-value state), answers, and only then swaps the old turn for the new one in a single write. A stale `turn_id`, a missing session, or a turn already folded into the summary returns `409`, and the original question and answer stay as they were. Chats saved before this feature have no `turn_id` and cannot be edited.
* Starter questions loaded from `/api/v1/suggestions`, with built-in fallbacks from `portals.js`.
* In development, Vite proxies `/api` to `http://localhost:8000`, so no CORS setup is needed.

---

### Widget screenshots

![Scout widget showing starter questions on the client portal](assets/starter-questions.png)

*Starter questions shown when a new chat opens.*

![Chat history panel with the rename and delete menu](assets/chat-history.png)

*Chat history with rename and delete options.*

![Editing the last question in the widget](assets/edit-last-question.png)

*Editing the last question.*

---

## 3. Doc Sync Pipeline Walkthrough

```
[.mdx files] ➔ [Parse + Chunk] ➔ [Hash Diff vs Manifest] ➔ [Embed + Index] ➔ [Persist] ➔ [Starter Questions]
```

Triggered by any of: server startup (`AUTO_SYNC=true`), `POST /api/v1/sync`, or `python ingest.py`.

1. **Discovery**: each portal reads its folder under `docusaurus/docs/` (`DOCS_FOLDER_*`); all sub-folders are indexed.
2. **Parsing**: frontmatter is extracted, content is split by headings into atomic blocks, then packed into chunks of about 160 words. Each chunk keeps its section heading and Docusaurus URL.
3. **Diffing**: the SHA-256 hash and embedding model name of each document are compared with `.index-manifest.json`.
4. **Incremental update**: removed and changed documents are dropped from FAISS (the index is rebuilt from the kept vectors) and BM25; new and changed documents are embedded and appended. Unchanged documents are skipped.
5. **Persistence**: `faiss.index`, `chunks.json` and `.index-manifest.json` are written only if something changed.
6. **Summary**: returns `{"added", "updated", "removed", "unchanged", "total_documents", "total_chunks"}` per portal.
7. **Starter questions**: regenerated only for portals whose docs changed (needs `GEMINI_API_KEY`; skipped gracefully otherwise).

---

## 4. Query & Generation Pipeline Walkthrough (`POST /api/v1/chat` and `/chat/stream`)

```
[Request] ➔ [Auth + Validation] ➔ [PII Mask] ➔ [Context Build] ➔ [Agent + Hybrid Search] ➔ [Persist] ➔ [Response]
```

1. **Rate limit & auth**: per-IP limit, then `portal_id` allowlist and `X-Portal-Key` check (`400` invalid portal, `403` bad key, `500` if the server has no key configured for that portal).
2. **Validation** (`ChatRequest`): trims whitespace, rejects empty input, enforces the 300-word limit.
3. **PII masking**: sensitive values are replaced with placeholders such as `[REDACTED_EMAIL]`; the categories found are returned in `pii_redacted`.
4. **Query normalization**: expands chat shorthand without altering technical terms.
5. **Small-talk shortcut**: exact greetings / thanks / capability questions return a canned reply with `mode="direct"`, zero tokens and no LLM call.
6. **Token check & context build**: the message is counted with Gemini's own counting API (`413` if over `MAX_INPUT_TOKENS`); the prompt is assembled from summary + exact values + recent history + the new question.
7. **Agent execution**, governed by the portal-scoped system prompt:
   * **Case A: Standalone question**: calls `search_knowledge_base` directly.
   * **Case B: Follow-up / ambiguous question**: calls `reformulate_question_from_history`, then searches.
   * **Case C: Retrieval**: dense + BM25 search, RRF fusion, relevance gate. If nothing passes, the query is reworded and retried up to 3 times.
   * **Case D: Grounding & synthesis**
     * **Relevant chunks found**: answer built only from those chunks, `mode="rag"`, sources attached.
     * **Nothing relevant**: `mode="refusal"`, `sources=[]`, answer `"I do not know based on the current portal's documentation."`
8. **Error safeguards**: if the primary model fails or times out, the fallback model is tried; if all models fail, the response degrades to a friendly `refusal`-mode message instead of a raw `500`.
9. **Persistence** (when `session_id` is sent): the masked turn is saved with its token counts; if older messages fell out of the budget, a background task updates the rolling summary.
10. **Response**: `/chat` returns the JSON `ChatResponse`. `/chat/stream` emits SSE events: `status` (progress), `answer` (full payload), `error`, and `done`.

---

### What the response modes look like

**Small talk (`direct`)**: an instant reply with no tokens used.

![Instant greeting reply](assets/small-talk-reply.png)

*A greeting on the client portal.*

**Grounded answer (`rag`)**: the answer ends with server-built sources.

![Pricing answer with source chips](assets/answer-with-sources.png)

*A pricing question on the public portal.*

**Refusal (`refusal`)**: each portal only answers from its own docs.

![Client portal declining a pricing question](assets/portal-isolation-refusal.png)

*The same pricing question on the client portal is declined.*

---

## 5. API Reference

Base path: `/api/v1`. Portal endpoints require the `X-Portal-Key` header; `/sync` requires `X-Sync-Key`.

| Method | Path                          | Auth            | Description                                                                 |
|--------|-------------------------------|-----------------|-----------------------------------------------------------------------------|
| GET    | `/health`                     | none            | Status, LLM provider, embedding model, retrieval mode, per-portal document & chunk counts. |
| POST   | `/sync?portal_id=`            | `X-Sync-Key`    | Incrementally re-index one portal or all portals from the docs folder.       |
| POST   | `/chat`                       | `X-Portal-Key`  | Ask a question; returns a complete `ChatResponse`.                           |
| POST   | `/chat/stream`                | `X-Portal-Key`  | Same as `/chat`, streamed as server-sent events.                             |
| GET    | `/sessions?portal_id=`        | `X-Portal-Key`  | List saved chat sessions for a portal.                                       |
| GET    | `/sessions/{id}?portal_id=`   | `X-Portal-Key`  | Full session: turns, summary, state.                                         |
| GET    | `/sessions/{id}/tokens?portal_id=` | `X-Portal-Key` | Per-turn and total token usage for a session.                          |
| DELETE | `/sessions/{id}?portal_id=`   | `X-Portal-Key`  | Delete a session.                                                            |
| GET    | `/suggestions?portal_id=`     | `X-Portal-Key`  | Generated portal description + starter questions.                            |

The docs site's `static/` folder is also mounted at `/static`.

**Example request**

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -H "X-Portal-Key: <PORTAL_KEY_CLIENT>" \
  -d '{"question": "How do I reset my password?", "portal_id": "client", "session_id": "demo-session-1"}'
```

**Example response (abridged)**

```json
{
  "question": "How do I reset my password?",
  "answer": "1. Click **Forgot password** on the sign-in page ...",
  "portal_id": "client",
  "sources": [
    {
      "document": "client-documentation/getting-started/sign-in.mdx",
      "chunk_index": 2,
      "title": "Sign In",
      "section": "Resetting your password",
      "url": "/client-documentation/getting-started/sign-in#resetting-your-password",
      "snippet": "...",
      "distance": 0.742,
      "bm25_score": 6.118,
      "rrf_score": 0.03252,
      "retrieved_by": ["vector", "bm25"]
    }
  ],
  "mode": "rag",
  "usage": {"prompt_tokens": 1180, "completion_tokens": 96, "total_tokens": 1276},
  "session_id": "demo-session-1",
  "attempts_used": 1,
  "model": "gemini-3.5-flash-lite",
  "pii_redacted": []
}
```

**Common status codes**: `400` invalid portal / session id, `403` bad portal or sync key, `404` session not found, `413` message too long, `422` request validation failure, `429` rate limit exceeded, `500` server key not configured.

---

## 6. Configuration (Environment Variables)

Copy `backend/.env.example` to `backend/.env`. Key variables:

| Variable                          | Default                                  | Purpose                                                                 |
|-----------------------------------|------------------------------------------|-------------------------------------------------------------------------|
| `GEMINI_API_KEY`                  | *(required)*                             | Google Gemini API key.                                                  |
| `GEMINI_MODEL`                    | `gemini-3.5-flash-lite`                  | Primary model for answers.                                              |
| `FALLBACK_MODEL`                  | `gemini-3.5-flash`                       | Backup model tried if the primary fails or times out (empty = disabled).|
| `LLM_TIMEOUT_SECONDS`             | `60`                                     | Per-request LLM timeout.                                                |
| `MAX_OUTPUT_TOKENS`               | `4096`                                   | Output token cap.                                                       |
| `EMBEDDING_MODEL`                 | `BAAI/bge-small-en-v1.5`                 | Local SentenceTransformer model.                                        |
| `RETRIEVAL_MODE`                  | `hybrid`                                 | `hybrid`, `vector`, or `bm25`.                                          |
| `TOP_K` / `CANDIDATES`            | `4` / `20`                               | Final chunks returned / candidates pulled from each retriever.          |
| `RRF_K`                           | `60`                                     | RRF smoothing constant.                                                 |
| `VECTOR_WEIGHT` / `BM25_WEIGHT`   | `1.0` / `1.0`                            | Relative weight of each retriever in fusion.                            |
| `REFUSAL_DISTANCE`                | `1.4`                                    | Max L2 distance for a chunk to count as relevant.                       |
| `BM25_MIN_SCORE`                  | `3.0`                                    | Min BM25 score for a chunk to count as relevant.                        |
| `CHUNK_WORDS`                     | `160`                                    | Target chunk size in words.                                             |
| `MAX_SEARCH_ATTEMPTS`             | `3`                                      | Search retries per question.                                            |
| `DOCUSAURUS_DIR`                  | `../docusaurus`                          | Location of the Docusaurus project (`docs/` and `static/`).             |
| `DOCS_FOLDER_CLIENT` / `_PUBLIC` / `_ADMIN` | `client-documentation` / `govcon360-system-documentation` / `admin-documentation` | Docs folder for each portal. |
| `DOCS_ROOT_PUBLIC` / `_CLIENT` / `_ADMIN` | `user-guide` / `user-guide` / *(empty)* | Folder inside each portal's docs folder where its Docusaurus site starts (not part of the page URL). |
| `BASE_URL_CLIENT` / `_PUBLIC` / `_ADMIN` | *(empty)*                         | Path prefix (site `baseUrl`) added in front of citation links.          |
| `INDEXES_DIR` / `SESSIONS_DIR` / `LOGS_DIR` | `./data/indexes` / `./data/sessions` / `./logs` | Storage locations.                                  |
| `AUTO_SYNC`                       | `true`                                   | Sync docs automatically on startup.                                     |
| `PORTAL_KEY_CLIENT` / `_PUBLIC` / `_ADMIN` | *(required)*                      | Per-portal secrets. An empty key makes that portal's endpoints return `500`. |
| `SYNC_ADMIN_KEY`                  | *(required for `/sync`)*                 | Secret for the sync endpoint.                                           |
| `CORS_ORIGINS`                    | local dev origins                        | Comma-separated allowed browser origins.                                |
| `RATE_LIMIT_REQUESTS` / `_WINDOW_SECONDS` | `30` / `60`                      | Per-IP rate limit.                                                      |
| `TRUST_PROXY`                     | `false`                                  | Set `true` only behind a proxy that overwrites `X-Forwarded-For`.       |
| `SUGGESTIONS_ENABLED` / `_COUNT` / `_MAX_PAGES` | `true` / `5` / `60`        | Starter-question generation.                                            |
| `MAX_HISTORY_TURNS`               | `6`                                      | Max past turns accepted from a stateless client (`history` is capped at 2x this). |
| `MODEL_CONTEXT_WINDOW`, `RESERVED_FOR_OUTPUT`, `HISTORY_BUDGET`, `SUMMARY_MAX_TOKENS`, `MIN_RECENT_MESSAGES`, `MAX_INPUT_TOKENS`, `OVERHEAD_RESERVE_TOKENS` | `32000`, `1500`, `4000`, `400`, `4`, `4000`, `3500` | Token-budget tuning. Checked at startup by `validate_budget()`. |

Generate a strong key with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

**Frontend** (`frontend/.env`, copy from `.env.example`):

| Variable             | Purpose                                                                                   |
|----------------------|-------------------------------------------------------------------------------------------|
| `VITE_PORTAL_ID`     | Portal this widget answers from: `public`, `client` or `admin`.                           |
| `VITE_PORTAL_KEY`    | Matching `PORTAL_KEY_*` value from the backend. **Visible to anyone who opens the page**, so use it only for portals whose docs you are happy to expose to that audience. |
| `VITE_API_BASE`      | Leave empty in dev (Vite proxies `/api`); set to the backend's public URL in production.  |
| `VITE_DOCS_BASE_URL` | Docusaurus origin, so source chips become clickable links (e.g. `http://localhost:3001`). |

---

## 7. Running the Project

### Prerequisites
* Python 3.10+ and Node.js 18+
* A Google Gemini API key
* Your docs in `docusaurus/docs/` (the Docusaurus project sits at `../docusaurus` relative to `backend/`)

### Backend
```bash
cd backend
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env               # then fill in GEMINI_API_KEY and the portal keys
uvicorn app.main:app --reload --port 8000
```

With `AUTO_SYNC=true` the docs are indexed on startup. The first run downloads the embedding model, so it takes longer.

To index manually (run from `backend/`):
```bash
python ingest.py --portal all      # or: client | public | admin
```

Or trigger a sync over HTTP:
```bash
curl -X POST "http://localhost:8000/api/v1/sync?portal_id=client" -H "X-Sync-Key: <SYNC_ADMIN_KEY>"
```

Check that it is running:
```bash
curl http://localhost:8000/api/v1/health
```

### Frontend
```bash
cd frontend
npm install
cp .env.example .env               # set VITE_PORTAL_ID and VITE_PORTAL_KEY
npm run dev
```

Other scripts: `npm run build` (production bundle), `npm run preview`, `npm run lint`.

### Tests
```bash
cd backend
python -m unittest discover -s tests -v
```

---

## 8. Design Notes

* **Strict portal isolation**: separate indexes, separate keys, separate sessions. A question to one portal can never retrieve another portal's content.
* **Grounded by construction**: answers must come from retrieved chunks, a relevance gate refuses instead of guessing, and citation links are built by the server rather than the model.
* **Privacy first**: PII is masked before anything is logged, counted, searched, sent to the LLM or stored.
* **Cheap where possible**: greetings never reach the LLM, token counts are computed once per message, summaries are produced in the background, and the prompt keeps stable parts first to benefit from provider-side prefix caching.
* **Swappable providers**: `llm/base.py` defines the contracts for a Phase 2 move to an OpenAI-compatible endpoint (`LLM_PROVIDER=openai_compat`). That client is not implemented in this repository yet.
* **Phase 1 limits**: the rate limiter and session store are in-process / file-based, which suits a single instance. Portal keys are a stopgap that is meant to be replaced by JWT validation in `verify_portal_access()`.

---

## License

Released under the [MIT License](LICENSE).