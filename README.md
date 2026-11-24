# Multi-Portal Documentation Chatbot: Complete System Architecture & Flow
### (THIS IS AN AGENTIC RAG SYSTEM WITH HYBRID RETRIEVAL: FAISS VECTOR SEARCH + BM25, MERGED WITH RECIPROCAL RANK FUSION, ONE ISOLATED INDEX PER PORTAL)

<pre style="white-space: pre; overflow-x: auto; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, 'Liberation Mono', 'Courier New', monospace; font-size: 12px; line-height: 1.2;">
                               +-------------------+
                               |     CLIENT /      |
                               |    API CALLER     |
                               +---------+---------+
                                         |
         +-------------------------------+-------------------------------+
         |                                                               |
         v [POST /api/v1/sync]                                           v [POST /api/v1/chat]
+---------------------------------+                             +---------------------------------+
|     DOCUMENT SYNC FLOW          |                             |        USER QUERY FLOW          |
+---------------------------------+                             +---------------------------------+
|                                 |                             |                                 |
| 1. X-Sync-Key Check             |                             | 1. Rate Limit (per IP)          |
|    |---> [Fail] -> 403/500      |                             |    |---> [Exceeded] -> 429      |
|                                 |                             |                                 |
| 2. portal_id Check (optional)   |                             | 2. Pydantic Validation:         |
|    |---> [Invalid] -> 400       |                             |    Empty / >300 words?          |
|                                 |                             |    |---> [Yes] -> 422 Error     |
| 3. Scan docs/<portal>/**.mdx    |                             |                                 |
|    (skip files starting _ or .) |                             | 3. X-Portal-Key Check           |
|                                 |                             |    |---> [Fail] -> 400/403/500  |
| 4. Compare with manifest:       |                             |                                 |
|    content hash + embed model   |                             | 4. PII Masking (question +      |
|    -> added / updated / removed |                             |    history) BEFORE LLM + logs   |
|                                 |                             |                                 |
| 5. Heading-aware Chunking       |                             | 5. Route to THIS portal's store |
|    (code / tables kept whole)   |                             |    Build Prompt (History+Query) |
|                                 |                             |                                 |
| 6. Generate Vector Embeddings   |                             | 6. Build tools + Gemini config  |
|    (SentenceTransformer / BGE)  |                             |    (Max tokens = 4096)          |
|                                 |                             +----------------+----------------+
| 7. Add to portal FAISS + BM25   |                                              |
|    (IndexFlatL2)                |                                              v
|                                 |                             +---------------------------------+
| 8. Save Disk State              |                             |        AGENT DECISION TREE      |
|    - faiss.index                |                             +---------------------------------+
|    - chunks.json                |                                              |
|    - .index-manifest.json       |                                              +---> [Greeting / Small Talk]
|                                 |                                              |     Mode: "direct" | Sources: []
| 9. Return Counts                |                                              |
|    {"added": N, "updated": N,   |                                              +---> [Contextual / Ambiguous Question]
|     "removed": N, ...}          |                                              |     Calls: reformulate_question_from_history()
+---------------------------------+                                              |     Rewrites query using prior turns
                                                                                 |     Then routes to Hybrid Search
                                                                                 |
                                                                                 +---> [Standalone Portal Question]
                                                                                       Calls: search_knowledge_base(query)
                                                                                               |
                                                                                               v
                                                                                +---------------------------------+
                                                                                |    HYBRID SEARCH & THRESHOLD    |
                                                                                +---------------------------------+
                                                                                | 1. FAISS vector top-N (meaning) |
                                                                                | 2. BM25 top-N (exact words)     |
                                                                                | 3. RRF fuse, dist<=T or BM25>=M |
                                                                                |    |                            |
                                                                                |    +-> [No chunks pass]         |
                                                                                |    |   Returns: []              |
                                                                                |    |   Mode: "refusal"          |
                                                                                |    |   Answer: "I do not know..."
                                                                                |    |                            |
                                                                                |    +-> [Chunks pass]            |
                                                                                |        Returns: relevant_chunks |
                                                                                |        Mode: "rag"              |
                                                                                |        Answer: Context synthesis|
                                                                                +----------------+----------------+
                                                                                                 |
                                                                                                 v
                                                                                +---------------------------------+
                                                                                |    RESPONSE & LOGGING           |
                                                                                +---------------------------------+
                                                                                | 1. Tool loop (google-genai)     |
                                                                                |    Mode set by the server       |
                                                                                |    - Gemini APIError caught     |
                                                                                |    - Tool errors caught         |
                                                                                |                                 |
                                                                                | 2. Server builds citations      |
                                                                                |    (url, section, scores, imgs) |
                                                                                |                                 |
                                                                                | 3. Log masked Q/A + token usage |
                                                                                |    (history is NOT stored;      |
                                                                                |     client sends it each time)  |
                                                                                |                                 |
                                                                                | 4. Return JSON to Client (200)  |
                                                                                +---------------------------------+

</pre>

---

## 0. What changed: Multi-portal isolation, security guardrails, hybrid retrieval (BM25 + Reciprocal Rank Fusion) and docusaurus ingestion

### Why hybrid
| Retriever | Good at | Weak at |
|---|---|---|
| **Vector (FAISS + BGE)** | meaning: "how do I sign in" finds "Log in to your account" | exact tokens: field names, codes, API paths, rare words |
| **BM25 (keywords)** | exact words: `userId`, `Request a quote`, `CAGE` | synonyms and paraphrases |

Both searches run on every question, and **Reciprocal Rank Fusion (RRF)** merges the two ranked lists:

```
RRF(chunk) = 1 / (60 + rank_in_vector_list)  +  1 / (60 + rank_in_bm25_list)
```
A chunk near the top of BOTH lists wins. RRF only uses rank positions, so the incompatible score scales
(L2 distance vs BM25 score) never have to be normalised.

```
question
   |-- embed ----> FAISS top-N   --\
   |                                 >--> RRF (hybrid.py) --> best k --> relevance gate --> LLM
   '-- tokenize -> BM25  top-N   --/
```

**Relevance gate (refusal).** RRF scores are rank-based, so rank 1 looks "good" even when nothing in the knowledge base
is relevant. The refusal decision therefore uses the original signals: a chunk is kept if
`distance <= REFUSAL_DISTANCE` **or** `bm25_score >= BM25_MIN_SCORE`. If nothing is kept the answer is
`"I do not know based on the current portal's documentation."`

### Why one index per portal
There are three portals: `client`, `public` and `admin`. Each portal has its **own** FAISS index, BM25 index and manifest
on disk, and a request can only ever search the portal it was authorised for (checked with that portal's `X-Portal-Key`).
The model is also told it is the assistant for that one portal only. Content from one portal can never be retrieved for another.

### Input: the MDX generator output
Put the generated site in a folder called `docusaurus` (path set by `DOCUSAURUS_DIR`):

```
docusaurus/
  docs/
    admin/    index.mdx, getting-started/signing-in.mdx, administration/users.mdx ...
    client/   ...
    public/   ...
  static/
    img/admin/*.png   img/client/*.png   img/public/*.png
```
* The first folder under `docs/` is the **portal**. Only `docs/<portal>/**` is indexed into that portal's store, and a
  document is identified by its path (`admin/getting-started/reset-password.mdx`).
* Both `.mdx` and `.md` files are read. Files or folders whose name starts with `.` or `_` (for example `_category_.json`) are skipped.
* `mdx_loader.py` removes front matter, imports, admonition markers and link targets, keeps fenced code blocks (including
  mermaid) and tables whole, splits each page by heading (`Endpoints > GET /users` is kept as the chunk's `section`), and
  records the page's screenshots.
* Title + section are placed in front of each chunk before embedding and keyword indexing.
* Each chunk gets a clickable Docusaurus URL (for example `/admin/getting-started/reset-password#log-in-to-your-account`),
  built by `url_mapper.py` from the path, the front matter `slug` / `id` and the heading. The prefix per portal comes from `BASE_URL_*`.
* `docusaurus/static` is served at `/static`, so `![x](/img/admin/login.png)` in a page becomes
  `/static/img/admin/login.png` in `sources[].images` (only if the file exists).
* `POST /api/v1/sync` (and the app on startup, `AUTO_SYNC`) adds new pages, re-indexes changed pages (content hash) and
  removes deleted pages. Unchanged pages cost nothing. If you change `EMBEDDING_MODEL` or `CHUNK_WORDS`, the affected
  documents are re-embedded automatically on the next sync.
* Ask about one portal with `{"question": "...", "portal_id": "admin"}` and the matching `X-Portal-Key` header.

---

## 1. Module Responsibilities & Architecture

Designed cleanly to prevent circular imports across modules:

### `config.py`
Central settings loader. Reads `.env` once (via `python-dotenv`) and exposes a single `settings` object plus `ALLOWED_PORTALS = ("client", "public", "admin")`. Every other module imports from here instead of calling `os.getenv()`.

### `models.py`
Pure Pydantic v2 data schemas (only depends on `config.py` for the history limit):
* **`ChatTurn`**: One history message (`role` = `user` / `assistant`, `content` up to 4000 characters).
* **`ChatRequest`**: Validates incoming queries — `question` is stripped, must not be empty/whitespace-only and is limited to 300 words; `portal_id` must be `client`, `public` or `admin`; `history` is capped to the last `MAX_HISTORY_TURNS * 2` messages.
* **`RetrievedSource`**: Structured provenance for each citation (`document`, `chunk_index`, `portal`, `title`, `section`, `url`, `snippet`, `distance`, `bm25_score`, `rrf_score`, `retrieved_by`, `images`).
* **`TokenUsage`**: `prompt_tokens`, `completion_tokens`, `total_tokens`.
* **`ChatResponse`**: Outbound payload contract (`question`, `answer`, `portal_id`, `sources`, `mode`, `usage`).

### `hybrid.py`
Dependency-free keyword search and fusion:
* **`tokenize()`**: lowercase, split on non-alphanumerics, drop stop-words, light suffix stemming.
* **`BM25Index`**: incremental Okapi BM25 (`k1=1.5`, `b=0.75`). Position `i` here is the same chunk as FAISS vector `i` and `records[i]`. It is rebuilt from `chunks.json` on startup (never saved separately).
* **`reciprocal_rank_fusion()`**: merges ranked lists with `weight / (k + rank)`; `k=60`.

### `mdx_loader.py`
Reads `docusaurus/docs/<portal>/**` (`.mdx` / `.md`): YAML front matter, MDX cleanup, heading-aware chunking, image extraction, SHA-256 content hash, and `resolve_image_urls()` for `docusaurus/static`.
* Code blocks, mermaid diagrams and tables are treated as **atomic blocks** and are never split in the middle. Blocks are packed into chunks of up to `CHUNK_WORDS` words.
* Sections shorter than 25 words are merged into the previous section.
* It only reads and splits text; it never embeds or indexes.

### `url_mapper.py`
Maps a chunk's relative path, front matter and section heading to a clickable Docusaurus URL: `/<portal>/<path>#<heading-slug>`. Respects front matter `slug`, uses front matter `id` when the file name is a UUID, and turns `index` pages into the folder URL.

### `embedder.py`
**`LocalEmbedder`** (implements `BaseEmbedder`): loads a `sentence-transformers` model lazily on first use (default `BAAI/bge-small-en-v1.5`, normalized embeddings). For BGE models it automatically adds the recommended query instruction prefix to search queries (not to documents).

### `store.py`
Manages the vector operations, persistence and retrieval, **one store per portal**:
* **`PortalStore`** (implements `BaseVectorStore` and `BaseRetriever`): the isolated FAISS + BM25 index for a single portal.
  * Storage directory: `INDEXES_DIR/<portal>/` containing `faiss.index`, `chunks.json` and `.index-manifest.json`.
  * On startup, `load()` restores all three files. If the FAISS vector count and the chunk count disagree, that portal is reset and re-indexed on the next sync. BM25 is rebuilt from `chunks.json`.
  * `sync_portal_docs()` compares the docs folder with the manifest (content hash **and** embedding model) and adds / updates / removes documents so the index matches the folder, then saves.
  * `search(query, k, mode=None)` runs FAISS vector search and BM25, fuses them with RRF and returns the best `k` chunks. Each result carries `distance`, `bm25_score`, `rrf_score` and `retrieved_by`.
  * `filter_relevant()` is the refusal gate (distance **or** BM25 score, depending on `RETRIEVAL_MODE`).
  * Sync and search take a lock so `POST /api/v1/sync` (worker thread) and `POST /api/v1/chat` never see a half-updated index.
* **`PortalRegistry`**: Holds one `PortalStore` per portal, shares a single embedder, exposes `get_store(portal_id)`, `sync_all(portal_id=None)` and `static_root`.
* **`REFUSAL_DISTANCE`** (default `1.4`, squared L2) and **`BM25_MIN_SCORE`** (default `3.0`): the two cutoffs of the relevance gate. Tune both on your real documents.

### `ai_client.py`
Orchestrates agent decisions, tool invocation, and LLM communication:
* Uses the **Google GenAI SDK** (`google-genai`): `genai.Client(api_key=...)` with the async `client.aio.models.generate_content()`. Settings: `GEMINI_API_KEY`, `GEMINI_MODEL`, `LLM_TIMEOUT_SECONDS`.
* **The tool loop is written explicitly** (`GeminiLLMClient._chat_with_tools`): ask Gemini, run the tool it requests, send the result back, repeat until it answers with plain text (max `MAX_TOOL_ROUNDS = 4`). The SDK's own automatic function calling is switched off, so a failing tool or an unknown tool name is reported back to the model instead of crashing the request.
* **Per-portal system prompt** (`build_portal_instructions`): tells the model it serves one portal only, how to route (small talk / follow-up / standalone), to keep exact technical terms, to answer only from retrieved chunks, and to reply with the exact refusal sentence when context is missing.
* **Agent Tools** (built as closures so the LLM only ever sees LLM-safe arguments, never internal objects like the store):
  * `reformulate_question_from_history(standalone_question)`: Rewrites ambiguous, pronoun-laden follow-ups into a self-contained query.
  * `search_knowledge_base(standalone_query)`: hybrid search (returns `TOP_K` chunks, default 4) through `store.search()`, then `store.filter_relevant()`; returns the **full text** of each kept chunk plus its title / section, or a fixed refusal payload when nothing survives. The portal comes from the verified request, never from the LLM.
* **Citations are built by the server**, from the chunks the search tool really returned (`build_sources()`), including clickable URLs, scores and screenshot URLs. The model only writes the answer text. The **mode is decided by the server** from what really happened: no search = `direct`, searched but nothing relevant = `refusal` (even if the model wrote an answer), searched and chunks used = `rag`.
* **`GeminiLLMClient.generate_answer()`**: Builds the history-aware prompt (`build_prompt`), runs the tool loop with `max_output_tokens=4096` (`MAX_OUTPUT_TOKENS`), logs token usage, and gracefully degrades on:
  * `errors.APIError` — Gemini connectivity, quota, bad key or bad model name (returns a friendly "temporarily unavailable" message).
  * Empty model text or too many tool rounds — a short "try again" message.
* **`create_llm_client()`**: picks the client from `LLM_PROVIDER`. `OpenAICompatLLMClient` is only a Phase 2 placeholder and raises `NotImplementedError`.

### `security.py`
* **`verify_portal_access(portal_id, portal_key)`**: checks `portal_id` is in the allowlist and that `X-Portal-Key` matches that portal's secret (`hmac.compare_digest`). If the secret is not configured the server answers `500`, never "allow".
* **`verify_sync_key()`**: FastAPI dependency protecting `POST /api/v1/sync` with `X-Sync-Key`.
* Phase 2: replace `verify_portal_access()` with Liferay OAuth2/JWT validation.

### `pii_masker.py`
Regex masking that runs on the question **and every history turn** before logging, retrieval or any LLM call: SSN, email, phone, labelled UEI, CAGE and NAICS codes, and `Client Name: ...`. Best effort, not a guarantee.

### `rate_limiter.py`
In-memory per-IP sliding-window limiter (`RATE_LIMIT_REQUESTS` per `RATE_LIMIT_WINDOW_SECONDS`) applied to `/chat`. `X-Forwarded-For` is only trusted when `TRUST_PROXY=true`. The counter lives in process memory, so with several workers each has its own.

### `interfaces.py`
Abstract base classes (`BaseEmbedder`, `BaseVectorStore`, `BaseRetriever`, `BaseLLMClient`) so the embedder, vector store and LLM can be swapped for cloud services in Phase 2.

### `ingest.py`
CLI to index docs without starting the server: `python ingest.py --portal all|client|public|admin`.

### `rag_app.py`
FastAPI web application entry point:
* Instantiates application-level singletons (`PortalRegistry`, the LLM client).
* Exposes HTTP routes: `GET /api/v1/health`, `POST /api/v1/sync`, `POST /api/v1/chat`; serves `docusaurus/static` at `/static`; applies CORS; syncs all portals on startup (`AUTO_SYNC`).
* **Keeps no chat history on the server.** The client sends `history` with each request.

### `logger_config.py`
Rotating file logging (`LOGS_DIR/chatbot.log`, 5 MB x 5 files) via `get_logger(__name__)`, plus single-line JSON records for `TOKEN_USAGE` and `CHAT_INTERACTION` (PII-masked question, answer, mode, citation URLs, redacted categories).

---

## 2. Ingestion Pipeline Walkthrough (`POST /api/v1/sync`)

```
[Request + X-Sync-Key] ➔ [Validate Key & portal_id] ➔ [Scan & Diff] ➔ [Chunk & Embed] ➔ [Persist State] ➔ [200 OK counts]
```

1. **Sync Request**: The client calls `POST /api/v1/sync` (optionally `?portal_id=client`) with the `X-Sync-Key` header. The same sync also runs for all portals on startup when `AUTO_SYNC=true`, or from the command line with `python ingest.py`.
2. **Pre-flight Checks**:
   * **Sync Key**: The header must match `SYNC_ADMIN_KEY`; returns `403 Forbidden` if wrong/missing and `500` if the key is not configured on the server.
   * **Portal Validation**: If `portal_id` is given it must be `client`, `public` or `admin`; returns `400 Bad Request` otherwise.
3. **Scan & Diff**: For each portal, `mdx_loader.load_portal_docs()` reads `docs/<portal>/**` (`.mdx` / `.md`, skipping names that start with `.` or `_`). Each document is compared with the manifest:
   * **added**: not in the manifest.
   * **updated**: content hash changed, **or** it was embedded with a different `EMBEDDING_MODEL`.
   * **removed**: in the manifest but no longer on disk.
   * **unchanged**: everything else (costs nothing).
4. **Processing & Indexing (`PortalStore`)**:
   * Removed and updated documents are deleted first (the FAISS index is rebuilt from the vectors that are kept; BM25 is rebuilt).
   * Documents are split by heading; code blocks, mermaid diagrams and tables are never split. Blocks are packed up to `CHUNK_WORDS` words (default `160`).
   * Embeds each chunk (title + section + text) with the configured model (`normalize_embeddings=True`).
   * Lazily creates a FAISS `IndexFlatL2` (sized to the embedding dimension) on first insert, then adds the vectors and the chunk text to BM25.
   * Appends `{"document", "chunk_index", "portal", "title", "section", "url", "category", "images", "text"}` records to `self.records` and updates `self.manifest[name]` with the hash, title, chunk count and embedding model.
5. **Disk Commit (`save`)** — only if something changed:
   * Writes `chunks.json` and `.index-manifest.json`.
   * Commits the FAISS index to `faiss.index` via `faiss.write_index`.
   * All three files live in `INDEXES_DIR/<portal>/`.
6. **Response**: Returns `HTTP 200 OK` with one summary per portal, for example `{"client": {"added": 3, "updated": 1, "removed": 0, "unchanged": 5, "total_documents": 9, "total_chunks": 41}, ...}`.

---

## 3. Query & Generation Pipeline Walkthrough (`POST /api/v1/chat`)

```
[User Query] ➔ [Rate Limit, Validation & Auth] ➔ [PII Mask] ➔ [Agent Execution / Decision Tree] ➔ [Log] ➔ [200 OK JSON]
```

1. **Request Submission**: Client sends a JSON payload `{"question": "...", "portal_id": "admin", "history": [...]}` with the `X-Portal-Key` header.
2. **Guardrails** (before anything expensive happens):
   * **Rate limit**: more than `RATE_LIMIT_REQUESTS` per window from one IP returns `429`.
   * **Pydantic Validation Boundary** (`ChatRequest`): trims whitespace, rejects empty/whitespace-only questions, rejects questions over 300 words, rejects an unknown `portal_id` (`422`), and keeps only the last `MAX_HISTORY_TURNS * 2` history messages.
   * **Portal access** (`verify_portal_access`): wrong/missing `X-Portal-Key` returns `403`; an unconfigured key returns `500`.
3. **PII Masking**: `mask_pii()` on the question and `mask_history()` on every history turn. Redacted categories are logged, never the raw values.
4. **Execution Setup**: The endpoint picks **that portal's** store from the registry and forwards the masked question and masked history to `llm_client.generate_answer()`.
5. **Prompt Preparation**: `build_prompt()` formats prior turns and the current question; `build_portal_instructions()` builds the system prompt for this portal.
6. **Model Execution (tool loop with `google-genai`)**:
   * **Case A: Small Talk / Greeting**
     * The model answers directly without invoking any tool.
     * **Output**: `ChatResponse(mode="direct", sources=[], answer="...")`
   * **Case B: Ambiguous / Contextual Query**
     * Detects unanchored pronouns or follow-up references (e.g., "Can I do that every day?").
     * Calls `reformulate_question_from_history` to produce a standalone query, then calls `search_knowledge_base`.
   * **Case C: Standalone Portal Query**
     * Calls `search_knowledge_base(standalone_query)` directly (returns `TOP_K` chunks).
     * The tool runs vector search and BM25 on this portal's index, fuses them with RRF, and keeps only chunks that pass the relevance gate (`distance <= REFUSAL_DISTANCE` or `bm25_score >= BM25_MIN_SCORE`).
   * **Case D: Grounding & Synthesis**
     * **Valid Context Found**: The model synthesizes an answer grounded exclusively in the retrieved chunks.
       * **Output**: `ChatResponse(mode="rag", sources=[RetrievedSource(...)], answer="...")`
     * **No Context Survives Threshold**: The tool returns a fixed refusal payload.
       * **Output**: `ChatResponse(mode="refusal", sources=[], answer="I do not know based on the current portal's documentation.")`
7. **Error Safeguards** (in `GeminiLLMClient.generate_answer`):
   * **`errors.APIError`**: Gemini connection drops, timeouts, quota or key problems are caught and converted into a `refusal`-mode `ChatResponse` instead of raising a `500`.
   * **Tool errors**: an exception inside a tool, or an unknown tool name, is sent back to the model as an error result.
   * **Runaway loop / empty text**: capped at `MAX_TOOL_ROUNDS = 4`, then a short "try again" message.
8. **Logging**: Writes the `TOKEN_USAGE` record and a `CHAT_INTERACTION` record (masked question, answer, mode, citation URLs, redacted categories).
9. **Client Response**: Serializes the `ChatResponse` model into JSON and returns `200 OK`. No history is stored on the server; the client must send it again next time.

---

## 4. API Reference

All routes are under `/api/v1` (except `/static`).

| Method | Path                      | Auth header      | Description                                              |
|--------|---------------------------|------------------|-----------------------------------------------------------|
| GET    | `/api/v1/health`          | none             | Health/info summary — status, LLM provider, embedding model, retrieval mode, document & chunk counts per portal. |
| POST   | `/api/v1/sync`            | `X-Sync-Key`     | Re-scans `docusaurus/docs`: indexes new pages, re-indexes changed pages, removes deleted pages. Optional query `?portal_id=client` for one portal. Returns counts per portal. |
| POST   | `/api/v1/chat`            | `X-Portal-Key`   | Submits a question and receives the answer with `sources`. Rate limited per IP. |
| GET    | `/static/...`             | none             | Screenshots from `docusaurus/static`. |

### `POST /api/v1/chat`

Request:
```json
{
  "question": "How do I reset my password?",
  "portal_id": "admin",
  "history": [
    {"role": "user", "content": "How do I sign in?"},
    {"role": "assistant", "content": "Open the sign-in page and ..."}
  ]
}
```

Response:
```json
{
  "question": "How do I reset my password?",
  "answer": "Markdown text ...",
  "portal_id": "admin",
  "mode": "rag",
  "sources": [{
    "document": "admin/getting-started/reset-password.mdx",
    "chunk_index": 1,
    "portal": "admin",
    "title": "Reset password",
    "section": "Reset your password",
    "url": "/admin/getting-started/reset-password#reset-your-password",
    "snippet": "first 16 words of the chunk ...",
    "distance": 0.82,
    "bm25_score": 4.1,
    "rrf_score": 0.03279,
    "retrieved_by": ["vector", "bm25"],
    "images": ["/static/img/admin/05-reset-password-screenshot.png"]
  }],
  "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
}
```
`mode` is `rag`, `direct` or `refusal`.

| Status | Meaning |
|---|---|
| `400` | Invalid `portal_id` (also on `/sync`). |
| `403` | Wrong or missing `X-Portal-Key` / `X-Sync-Key`. |
| `422` | Validation error (empty question, over 300 words, unknown portal). |
| `429` | Rate limit exceeded. |
| `500` | A required key (`PORTAL_KEY_*` / `SYNC_ADMIN_KEY`) is not configured on the server. |

---

## 5. Configuration (Environment Variables)

| Variable          | Default                                                              | Purpose                                            |
|-------------------|-----------------------------------------------------------------------|-----------------------------------------------------|
| `LLM_PROVIDER`    | `gemini`                                                              | `gemini` now; `openai_compat` is a Phase 2 placeholder and raises `NotImplementedError`. |
| `GEMINI_API_KEY`  | *(required)*                                                          | Google AI Studio / Gemini API key (`GOOGLE_API_KEY` also works). |
| `GEMINI_MODEL`    | `gemini-3.5-flash-lite`                                               | Gemini model id used for answers.                   |
| `MAX_OUTPUT_TOKENS` | `4096`                                                              | Output limit. Thinking models count their thinking tokens inside it, so do not set it too low. |
| `LLM_TIMEOUT_SECONDS` | `60`                                                              | Timeout for each Gemini request.                    |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5`                                              | sentence-transformers model (downloaded on first use). Changing it re-embeds all documents on the next sync. |
| `RETRIEVAL_MODE`  | `hybrid`                                                              | `hybrid`, `vector` or `bm25`. Useful for comparing results. |
| `TOP_K`           | `4`                                                                   | Chunks the search tool returns to the model.        |
| `CANDIDATES`      | `20`                                                                  | Candidates taken from each retriever before fusion. |
| `RRF_K`           | `60`                                                                  | RRF constant. Larger = flatter weighting of ranks.  |
| `VECTOR_WEIGHT` / `BM25_WEIGHT` | `1.0` / `1.0`                                           | Weight of each retriever inside RRF.                |
| `REFUSAL_DISTANCE`| `1.4`                                                                 | Max (squared L2) distance for a retrieved chunk to be considered relevant. |
| `BM25_MIN_SCORE`  | `3.0`                                                                 | Min BM25 score for a chunk to count as relevant (corpus dependent, tune it). |
| `CHUNK_WORDS`     | `160`                                                                 | Target chunk size in words. Whole blocks (code, tables, paragraphs) are packed, never split. |
| `DOCUSAURUS_DIR`  | `<project_dir>/docusaurus`                                            | Folder containing `docs/<portal>/...` and `static/...`. |
| `INDEXES_DIR`     | `<project_dir>/data/indexes`                                          | Directory for each portal's `faiss.index`, `chunks.json`, `.index-manifest.json`. |
| `LOGS_DIR`        | `<project_dir>/logs`                                                  | Log folder (`chatbot.log`, rotating 5 MB x 5).      |
| `AUTO_SYNC`       | `true`                                                                | Sync all portals when the app starts.               |
| `PORTAL_KEY_CLIENT` / `PORTAL_KEY_PUBLIC` / `PORTAL_KEY_ADMIN` | *(empty)*                | Per-portal secrets for the `X-Portal-Key` header. Empty = that portal returns `500`. |
| `SYNC_ADMIN_KEY`  | *(empty)*                                                             | Secret for the `X-Sync-Key` header. Empty = `/sync` returns `500`. |
| `BASE_URL_CLIENT` / `BASE_URL_PUBLIC` / `BASE_URL_ADMIN` | `/client` `/public` `/admin`   | URL prefix used for each portal's citation links.   |
| `CORS_ORIGINS`    | `http://localhost:3000,http://localhost:3001,http://localhost:3002,http://127.0.0.1:3000` | Comma-separated allowed browser origins. |
| `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_SECONDS` | `30` / `60`                         | Max chat requests per IP per window.                |
| `TRUST_PROXY`     | `false`                                                               | Trust `X-Forwarded-For` for the rate limiter. Set `true` only behind a proxy that overwrites that header. |
| `MAX_HISTORY_TURNS` | `6`                                                                 | Conversation turns kept from the client's `history` (x2 messages). |

Local development reads these from a `.env` file via `python-dotenv`. Generate each secret with
`python -c "import secrets; print(secrets.token_urlsafe(32))"` and never commit `.env`.

---

## 6. Running the Project (locally)

1. Install dependencies (Python 3.11 or newer is required by `google-genai`)
```bash
pip install -r requirements.txt
```

2. Create a `.env` file next to `rag_app.py` (copy `.env.example` and fill it in)
```
GEMINI_API_KEY=your-key-here
GEMINI_MODEL=gemini-3.5-flash-lite
PORTAL_KEY_CLIENT=<random secret>
PORTAL_KEY_PUBLIC=<random secret>
PORTAL_KEY_ADMIN=<random secret>
SYNC_ADMIN_KEY=<random secret>
```

3. Put the generated site next to `rag_app.py` (or set `DOCUSAURUS_DIR` in `.env` to wherever it is)
```
docusaurus/docs/admin|client|public/...
docusaurus/static/img/...
```

4. Start the server (the docs are indexed on startup; the first run downloads the embedding model)
```bash
uvicorn rag_app:app --reload --port 8000
```
Interactive API page: http://localhost:8000/docs

5. Try it
```bash
curl localhost:8000/api/v1/health
curl -X POST localhost:8000/api/v1/sync -H "X-Sync-Key: $SYNC_ADMIN_KEY"
curl -X POST "localhost:8000/api/v1/sync?portal_id=client" -H "X-Sync-Key: $SYNC_ADMIN_KEY"
curl -X POST localhost:8000/api/v1/chat -H "Content-Type: application/json" \
     -H "X-Portal-Key: $PORTAL_KEY_ADMIN" \
     -d '{"question": "How do I reset my password?", "portal_id": "admin", "history": []}'
```
After the MDX generator writes new pages, call `POST /api/v1/sync` again (no restart needed).

6. Optional: index from the command line without the server
```bash
python ingest.py --portal all      # or: client | public | admin
```

---
