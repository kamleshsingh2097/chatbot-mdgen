# AI Knowledge Assistant: Complete System Architecture & Flow
### (THIS IS AN AGENTIC RAG SYSTEM WITH HYBRID RETRIEVAL: FAISS VECTOR SEARCH + BM25, MERGED WITH RECIPROCAL RANK FUSION)

<pre style="white-space: pre; overflow-x: auto; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, 'Liberation Mono', 'Courier New', monospace; font-size: 12px; line-height: 1.2;">
                               +-------------------+
                               |     CLIENT /      |
                               |    API CALLER     |
                               +---------+---------+
                                         |
         +-------------------------------+-------------------------------+
         |                                                               |
         v [POST /documents]                                             v [POST /ask]
+---------------------------------+                             +---------------------------------+
|     DOCUMENT UPLOAD FLOW        |                             |        USER QUERY FLOW          |
+---------------------------------+                             +---------------------------------+
|                                 |                             |                                 |
| 1. Extension Check (.txt, etc.) |                             | 1. Pydantic Validation:         |
|    |---> [Fail] -> 400 Error    |                             |    Empty / >300 words?          |
|                                 |                             |    |---> [Yes] -> 422/400 Error |
| 2. Duplicate Check              |                             |    +---> [No]  -> Proceed       |
|    |---> [Exists] -> 409 Error  |                             |                                 |
|                                 |                             | 2. Build Prompt Template        |
| 3. UTF-8 Byte Decode            |                             |    (History + Current Query)    |
|    |---> [Fail] -> 400 Error    |                             |                                 |
|                                 |                             | 3. Build tools + Gemini config  |
| 4. Text Chunking                |                             |    (Max tokens = 1500)          |
|    (heading-aware, 120 / 20)    |                             +----------------+----------------+
|                                 |                                              |
| 5. Generate Vector Embeddings   |                                              v
|    (SentenceTransformer)        |                             +---------------------------------+
|                                 |                             |        AGENT DECISION TREE      |
| 6. Add to FAISS Index           |                             +---------------------------------+
|    (IndexFlatL2)                |                                              |
|                                 |                                              +---> [Greeting / Small Talk]
| 7. Save Disk State              |                                              |     Mode: "direct" | Sources: []
|    - faiss.write_index (.faiss) |                                              |
|    - json.dump (records.json)   |                                              +---> [Contextual / Ambiguous Question]
|                                 |                                              |     Calls: reformulate_question_from_history()
| 8. Return Confirmation          |                                              |     Rewrites query using prior turns
|    {"chunks_stored": N}         |                                              |     Then routes to Hybrid Search
+---------------------------------+                                              |
                                                                                 +---> [Standalone Company Question]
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
                                                                                |    RESPONSE & HISTORY UPDATE    |
                                                                                +---------------------------------+
                                                                                | 1. Tool loop (google-genai)     |
                                                                                |    Mode set by the server       |
                                                                                |    - Gemini APIError caught     |
                                                                                |    - Tool errors caught         |
                                                                                |                                 |
                                                                                | 2. Update In-Memory History:    |
                                                                                |    chat_history.append(user)    |
                                                                                |    chat_history.append(assistant|
                                                                                |                                 |
                                                                                | 3. Return JSON to Client (200)  |
                                                                                +---------------------------------+

</pre>

---

## 0. What changed: Hybrid retrieval (BM25 + Reciprocal Rank Fusion) and docusaurus ingestion

### Why hybrid
| Retriever | Good at | Weak at |
|---|---|---|
| **Vector (FAISS + MiniLM)** | meaning: "how do I sign in" finds "Login steps" | exact tokens: field names, codes, API paths, rare words |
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
`"I do not know based on the current knowledge base."`

### Input: the MDX generator output
Put the generated site in a folder called `docusaurus` (path set by `DOCUSAURUS_DIR`):

```
docusaurus/
  docs/
    admin/    index.mdx, getting-started/signing-in.mdx, developer-docs/apis/...
    client/   ...
    public/   ...
  static/
    img/admin/*.png   img/client/*.png   img/public/*.png
```
* The first folder under `docs/` is the **portal**. A document is identified by its path
  (`admin/getting-started/reset-password.mdx`), so the same file name in two portals stays two documents.
* `mdx_loader.py` removes front matter, admonitions, mermaid diagrams, link targets and table syntax, splits each
  page by heading (`Endpoints > GET /users` is kept as the chunk's `section`), and records the page's screenshots.
* Title + section are placed in front of each chunk before embedding and keyword indexing.
* `docusaurus/static` is served at `/static`, so `![x](/img/admin/login.png)` in a page becomes
  `/static/img/admin/login.png` in `sources[].images`.
* `POST /sync` (and the app on startup) adds new pages, re-indexes changed pages (content hash) and removes deleted
  pages. Unchanged pages cost nothing.
* Ask about one portal only with `{"question": "...", "portal": "admin"}`.

### Tests
`python test_hybrid.py` runs offline (fake embedder, nothing downloaded) and checks BM25, RRF, MDX cleaning, sync
(add / update / delete), portal filtering, persistence and the citation logic.

---

## 1. Module Responsibilities & Architecture

Designed cleanly to prevent circular imports across modules:

### `models.py`
Pure data schemas powered by Pydantic with zero internal dependencies on other project modules:
* **`AskRequest`**: Validates incoming queries via a `field_validator` — strips whitespace, rejects empty/whitespace-only content, and enforces a 300-word limit.
* **`SourceCitation`**: Structured provenance output (`document`, `chunk_index`, `snippet`, `distance`).
* **`AskApiResponse`** / **`RetrievedSource`**: Outbound payload contract (`question`, `answer`, `sources`, `mode`; each source also has portal, title, section, scores and screenshot URLs).
* **`AskResponse`**: The old structured-output schema from the OpenAI Agents version. It is no longer used by `ai_client.py` and is kept only for reference.

### `hybrid.py` (new)
Dependency-free keyword search and fusion:
* **`tokenize()`**: lowercase, split on non-alphanumerics, drop stop-words, light suffix stemming.
* **`BM25Index`**: incremental Okapi BM25 (`k1=1.5`, `b=0.75`). Position `i` here is the same chunk as FAISS vector `i` and `records[i]`. It is rebuilt from `records.json` on startup (never saved separately).
* **`reciprocal_rank_fusion()`**: merges ranked lists with `weight / (k + rank)`; `k=60`.

### `mdx_loader.py` (new)
Reads `docusaurus/docs/<portal>/**.mdx`: front matter, MDX cleanup, heading-aware chunking, image extraction, and `resolve_image_urls()` for `docusaurus/static`. It only reads and splits text; it never embeds or indexes.

### `store.py`
Manages the vector operations, text chunking, and persistence layer:
* **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (loaded once at module import) generates 384-dimensional, normalized embeddings via `embed_text()`.
* **`KnowledgeStore`**: Coordinates chunking, FAISS indexing, and disk persistence:
  * Resolves its storage directory in priority order: an explicit `storage_dir` argument → the `STORAGE_DIR` environment variable → a local `./data` folder next to the code.
  * On startup, `load()` restores `records.json` (chunk metadata + document registry) and `index.faiss` (the FAISS index) if present; if the FAISS file is missing/corrupt, a fresh `IndexFlatL2` is created.
  * `add_document()` chunks text, embeds each chunk, appends the vectors to the FAISS index, and calls `save()` to persist state synchronously after every upload.
  * `search(question, k, portal=None, mode=None)` runs vector search and BM25, fuses them with RRF and returns the best `k` chunks. Each result carries `distance`, `bm25_score`, `rrf_score` and `retrieved_by`.
  * `filter_relevant()` is the refusal gate (distance **or** BM25 score).
  * `sync_docusaurus()` adds / updates / removes pages so the index matches the docs folder; `add_document()` handles single uploads.
  * add / remove / search take a lock so `POST /sync` (worker thread) and `POST /ask` never see a half-updated index.
* **`RagPipeline`**: Thin orchestration bridge that lazily constructs an `LLMClient` and delegates to it from the API routing layer.
* **`REFUSAL_DISTANCE`** (default `1.4`, squared L2) and **`BM25_MIN_SCORE`** (default `3.0`): the two cutoffs of the relevance gate. Tune both on your real documents.

### `ai_client.py`
Orchestrates agent decisions, tool invocation, and LLM communication:
* Uses the **Google GenAI SDK** (`google-genai`): `genai.Client(api_key=...)` with the async `client.aio.models.generate_content()`. Settings: `GEMINI_API_KEY`, `GEMINI_MODEL`. No endpoint URL is needed, and the OpenAI SDK / `openai-agents` are no longer used.
* **The tool loop is written explicitly** (`LLMClient._chat_with_tools`): ask Gemini, run the tool it requests, send the result back, repeat until it answers with plain text (max `MAX_TOOL_ROUNDS = 4`). The SDK's own automatic function calling is switched off, so a failing tool or an unknown tool name is reported back to the model instead of crashing the request.
* **Agent Tools** (built as closures so the LLM only ever sees LLM-safe arguments, never internal objects like `store`):
  * `reformulate_question_from_history(standalone_question)`: Rewrites ambiguous, pronoun-laden follow-ups into a self-contained query.
  * `search_knowledge_base(standalone_query)`: hybrid search (returns `TOP_K` chunks, default 4) through `store.search()`, then `store.filter_relevant()`; returns the **full text** of each kept chunk plus its portal / title / section, or a fixed refusal payload when nothing survives. The portal filter comes from the API request, not from the LLM.
* **Citations are built by the server**, from the chunks the search tool really returned (`build_sources()`), including scores and screenshot URLs. The model only writes the answer text. The **mode is decided by the server** from what really happened: no search = `direct`, searched but nothing relevant = `refusal` (even if the model wrote an answer), searched and chunks used = `rag`.
* **`LLMClient.generate_answer()`**: Builds the history-aware prompt (`build_prompt`), runs the tool loop with `max_output_tokens=4096` (`MAX_OUTPUT_TOKENS`), logs token usage, and gracefully degrades on:
  * `errors.APIError` — Gemini connectivity, quota, bad key or bad model name.
  * Empty model text or too many tool rounds — a short "try again" message.

### `rag_app.py`
FastAPI web application entry point:
* Instantiates application-level singletons (`KnowledgeStore`, `RagPipeline`, in-memory `chat_history` list).
* Exposes HTTP routes: `GET /`, `GET /documents`, `POST /documents`, `POST /sync` and `POST /ask`; serves `docusaurus/static` at `/static`; syncs the docs folder on startup (`AUTO_SYNC`).

### `logger_config.py`
Establishes a unified application-wide logging format (timestamps, logger origin/module name, severity level) via `get_logger(__name__)`, used consistently across all modules.

---

## 2. Ingestion Pipeline Walkthrough (`POST /documents`)

```
[Upload File] ➔ [Validate Ext & Dups] ➔ [Decode UTF-8] ➔ [Chunk & Embed] ➔ [Persist State] ➔ [201 Created]
```

1. **Upload Request**: The client dispatches a file via `multipart/form-data`.
2. **Pre-flight Checks**:
   * **Extension Validation**: Confirms the filename ends in an accepted extension (`.txt`, `.md`, `.mdx`, `.docx`, `.pdf`); returns `400 Bad Request` (`"only docx,md,txt,pdf files are allowed"`) if invalid.
   * **Duplicate Detection**: Verifies the filename does not already exist in `store.documents`; returns `409 Conflict` if it does.
3. **Payload Parsing**: The upload is read asynchronously and decoded as UTF-8. A `UnicodeDecodeError` immediately yields `400 Bad Request` (`"File could not be parsed. Please upload a valid UTF-8 text file."`).
4. **Processing & Indexing (`store.add_document`)**:
   * `.md` / `.mdx` files are split by heading (see `mdx_loader.py`); other files use sliding word windows. Defaults are `CHUNK_WORDS=120` and `CHUNK_OVERLAP=20` (the old `15` / `3` was far too small for documentation pages).
   * Embeds each chunk with `all-MiniLM-L6-v2` (`normalize_embeddings=True`).
   * Lazily creates a FAISS `IndexFlatL2` (sized to the embedding dimension) on first insert, then adds each vector.
   * Appends `{"document", "chunk_index", "text"}` records to `self.records` and updates `self.documents[name]` with the chunk count.
5. **Disk Commit (`save`)**:
   * Writes `self.documents` and `self.records` to `records.json`.
   * Commits the FAISS index to `index.faiss` via `faiss.write_index`.
6. **Response**: Returns `HTTP 201 Created` with `{"document", "chunks_stored", "total_chunks"}`.

---

## 3. Query & Generation Pipeline Walkthrough (`POST /ask`)

```
[User Query] ➔ [Pydantic Validation] ➔ [Agent Execution / Decision Tree] ➔ [History Commit] ➔ [200 OK JSON]
```

1. **Request Submission**: Client sends a JSON payload: `{"question": "..."}`.
2. **Pydantic Validation Boundary** (`AskRequest.validate_question`):
   * Trims whitespace padding.
   * Rejects empty payloads or strings consisting only of spaces.
   * Rejects questions exceeding a 300-word limit.
3. **Execution Setup**: The endpoint forwards the validated question and the current in-memory `chat_history` to `pipeline.answer()`.
4. **Prompt Preparation**: `build_prompt()` formats prior turns (`build_history`) and the current question into `RAG_CONTEXT_TEMPLATE`.
5. **Model Execution (tool loop with `google-genai`)** — governed by `AGENT_INSTRUCTIONS`:
   * **Case A: Small Talk / Greeting**
     * The model answers directly without invoking any tool.
     * **Output**: `AskApiResponse(mode="direct", sources=[], answer="...")`
   * **Case B: Ambiguous / Contextual Query**
     * Detects unanchored pronouns or follow-up references (e.g., "Can I do that every day?").
     * Calls `reformulate_question_from_history` to produce a standalone query, then routes it to vector search.
   * **Case C: Standalone Domain Query**
     * Calls `search_knowledge_base(standalone_query, top_k=4)` directly.
     * The tool runs vector search and BM25, fuses them with RRF, and keeps only chunks that pass the relevance gate (`distance <= REFUSAL_DISTANCE` or `bm25_score >= BM25_MIN_SCORE`).
   * **Case D: Grounding & Synthesis**
     * **Valid Context Found**: The model synthesizes an answer grounded exclusively in the retrieved chunks.
       * **Output**: `AskApiResponse(mode="rag", sources=[RetrievedSource(...)], answer="...")`
     * **No Context Survives Threshold**: The tool returns a fixed refusal payload.
       * **Output**: `AskApiResponse(mode="refusal", sources=[], answer="I do not know based on the current knowledge base.")`
6. **Error Safeguards** (in `LLMClient.generate_answer`):
   * **`errors.APIError`**: Gemini connection drops, timeouts, quota or key problems are caught and converted into a `refusal`-mode `AskApiResponse` instead of raising a `500`.
   * **Tool errors**: an exception inside a tool, or an unknown tool name, is sent back to the model as an error result.
7. **History Update**:
   * Appends `{"role": "user", "content": request.question}` to `chat_history`.
   * Appends `{"role": "assistant", "content": result.answer}` to `chat_history`.
8. **Client Response**: Serializes the `AskApiResponse` model into JSON and returns `200 OK`.

---

## 4. API Reference

| Method | Path         | Description                                              |
|--------|--------------|-----------------------------------------------------------|
| GET    | `/`          | Health/info summary — app name, version, document & chunk counts. |
| GET    | `/documents` | Lists indexed documents with their chunk counts.           |
| POST   | `/documents` | Uploads and indexes a `.txt`, `.md`, `.mdx`, `.docx`, or `.pdf` file (`multipart/form-data`, optional form field `portal`). |
| POST   | `/sync`      | Re-scans `docusaurus/docs`: indexes new pages, re-indexes changed pages, removes deleted pages. Returns counts. |
| GET    | `/static/...`| Screenshots from `docusaurus/static`. |
| POST   | `/ask`       | Submits a question (`{"question": "...", "portal": "admin"}`; `portal` is optional) and receives the answer with `sources` (document, portal, title, section, snippet, distance, bm25_score, rrf_score, retrieved_by, images). |

---

## 5. Configuration (Environment Variables)

| Variable          | Default                                                              | Purpose                                            |
|-------------------|-----------------------------------------------------------------------|-----------------------------------------------------|
| `GEMINI_API_KEY`  | *(required)*                                                          | Google AI Studio / Gemini API key (`GOOGLE_API_KEY` also works). |
| `GEMINI_MODEL`    | `gemini-3.6-flash`                                                    | Gemini model id used for answers.                   |
| `MAX_OUTPUT_TOKENS` | `4096`                                                              | Output limit. Thinking models count their thinking tokens inside it, so do not set it too low. |
| `LLM_TIMEOUT_SECONDS` | `60`                                                              | Timeout for each Gemini request.                    |
| `TOP_K`           | `4`                                                                   | Chunks the search tool returns to the model.        |
| `STORAGE_DIR`     | `<project_dir>/data`                                                  | Directory for `records.json` and `index.faiss`.     |
| `DOCUSAURUS_DIR`  | `<project_dir>/docusaurus`                                            | Folder containing `docs/<portal>/...` and `static/...`. |
| `AUTO_SYNC`       | `true`                                                                | Sync the docs folder when the app starts.           |
| `RETRIEVAL_MODE`  | `hybrid`                                                              | `hybrid`, `vector` (old behaviour) or `bm25`. Useful for comparing results. |
| `REFUSAL_DISTANCE`| `1.4`                                                                 | Max L2 distance for a retrieved chunk to be considered relevant. |
| `BM25_MIN_SCORE`  | `3.0`                                                                 | Min BM25 score for a chunk to count as relevant (corpus dependent, tune it). |
| `RRF_K`           | `60`                                                                  | RRF constant. Larger = flatter weighting of ranks.  |
| `VECTOR_WEIGHT` / `BM25_WEIGHT` | `1.0` / `1.0`                                           | Weight of each retriever inside RRF.                |
| `CANDIDATES`      | `20`                                                                  | Candidates taken from each retriever before fusion. |
| `CHUNK_WORDS` / `CHUNK_OVERLAP` | `120` / `20`                                            | Chunk size and overlap in words.                    |

Local development reads these from a `.env` file via `python-dotenv`.

---

## 6. Running the Project (locally)

1. Install dependencies (Python 3.11 or newer is required by `google-genai`)
```bash
pip install -r requirements.txt
```

2. Create a `.env` file next to `rag_app.py`
```
GEMINI_API_KEY=your-key-here
GEMINI_MODEL=gemini-3.6-flash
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
curl localhost:8000/
curl -X POST localhost:8000/sync
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "How do I reset my password?", "portal": "admin"}'
```
After the MDX generator writes new pages, call `POST /sync` again (no restart needed).

6. Optional: run the offline tests
```bash
python test_hybrid.py
```

---
<img width="2560" height="1600" alt="Screenshot 2026-09-13 at 12 12 07 PM" src="https://github.com/user-attachments/assets/f3d64f1b-75db-4910-aaec-b8ca0a653796" />

---
<img width="2560" height="1600" alt="Screenshot 2026-09-13 at 12 16 31 PM" src="https://github.com/user-attachments/assets/c01ddb8a-c11e-42fa-9152-13f91a1017ea" />
