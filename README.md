# AI Knowledge Assistant: Complete System Architecture & Flow
### (THIS IS AN AGENTIC RAG SYSTEM)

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
|                                 |                             | 3. Initialize Agent & Runner    |
| 4. Text Chunking                |                             |    (Max tokens = 1500)          |
|    (chunk_size=15, overlap=3)   |                             +----------------+----------------+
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
|    {"chunks_stored": N}         |                                              |     Then routes to Vector Search
+---------------------------------+                                              |
                                                                                 +---> [Standalone Company Question]
                                                                                       Calls: search_vector_index(query)
                                                                                               |
                                                                                               v
                                                                                +---------------------------------+
                                                                                |      VECTOR SEARCH & THRESHOLD  |
                                                                                +---------------------------------+
                                                                                | 1. Query Embeddings Generated   |
                                                                                | 2. FAISS Top-K Search           |
                                                                                | 3. Filter: dist <= REFUSAL_DIST |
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
                                                                                | 1. Enforce Structured Output    |
                                                                                |    Schema: AskResponse          |
                                                                                |    - ModelBehaviorError catch   |
                                                                                |    - OpenAIError catch          |
                                                                                |                                 |
                                                                                | 2. Update In-Memory History:    |
                                                                                |    chat_history.append(user)    |
                                                                                |    chat_history.append(assistant|
                                                                                |                                 |
                                                                                | 3. Return JSON to Client (200)  |
                                                                                +---------------------------------+

</pre>

---

## 1. Module Responsibilities & Architecture

Designed cleanly to prevent circular imports across modules:

### `models.py`
Pure data schemas powered by Pydantic with zero internal dependencies on other project modules:
* **`AskRequest`**: Validates incoming queries via a `field_validator` — strips whitespace, rejects empty/whitespace-only content, and enforces a 300-word limit.
* **`SourceCitation`**: Structured provenance output (`document`, `chunk_index`, `snippet`, `distance`).
* **`AskResponse`**: Outbound payload contract (`question`, `answer`, `sources`, `mode`).

### `store.py`
Manages the vector operations, text chunking, and persistence layer:
* **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (loaded once at module import) generates 384-dimensional, normalized embeddings via `embed_text()`.
* **`KnowledgeStore`**: Coordinates chunking, FAISS indexing, and disk persistence:
  * Resolves its storage directory in priority order: an explicit `storage_dir` argument → the `STORAGE_DIR` environment variable (used by Docker, e.g. `/app/data`) → a local `./data` fallback.
  * On startup, `load()` restores `records.json` (chunk metadata + document registry) and `index.faiss` (the FAISS index) if present; if the FAISS file is missing/corrupt, a fresh `IndexFlatL2` is created.
  * `add_document()` chunks text, embeds each chunk, appends the vectors to the FAISS index, and calls `save()` to persist state synchronously after every upload.
  * `search()` embeds the query and returns the top-`k` nearest chunks with rounded L2 distances.
* **`RagPipeline`**: Thin orchestration bridge that lazily constructs an `LLMClient` and delegates to it from the API routing layer.
* **`REFUSAL_DISTANCE`**: Configurable via env var (default `1.4`) — the L2 distance cutoff beyond which a retrieved chunk is treated as irrelevant.

### `ai_client.py`
Orchestrates agent decisions, tool invocation, and LLM communication:
* Connects via `AsyncOpenAI`, pointed at Gemini's OpenAI-compatible endpoint (`GEMINI_ENDPOINT`, `GEMINI_API_KEY`, `GEMINI_MODEL`) using the `openai-agents` SDK's `set_default_openai_client` / `set_default_openai_api("chat_completions")`.
* **Agent Tools** (built as closures so the LLM only ever sees LLM-safe arguments, never internal objects like `store`):
  * `reformulate_question_from_history(standalone_question)`: Rewrites ambiguous, pronoun-laden follow-ups into a self-contained query.
  * `search_vector_index(standalone_query, top_k=3)`: Embeds the query, retrieves via `store.search()`, and prunes results whose distance exceeds `REFUSAL_DISTANCE`; returns a fixed refusal payload when nothing survives.
* **`LLMClient.generate_answer()`**: Builds the history-aware prompt (`build_prompt`), runs the `Agent` via `Runner.run()` with `output_type=AskResponse` and `max_tokens=1500`, logs token usage, and gracefully degrades on:
  * `ModelBehaviorError` — malformed/unparsable structured output.
  * `OpenAIError` — upstream connectivity or timeout failures.

### `rag_app.py`
FastAPI web application entry point:
* Instantiates application-level singletons (`KnowledgeStore`, `RagPipeline`, in-memory `chat_history` list).
* Exposes HTTP routes: `GET /`, `GET /documents`, `POST /documents`, and `POST /ask`.

### `logger_config.py`
Establishes a unified application-wide logging format (timestamps, logger origin/module name, severity level) via `get_logger(__name__)`, used consistently across all modules.

---

## 2. Ingestion Pipeline Walkthrough (`POST /documents`)

```
[Upload File] ➔ [Validate Ext & Dups] ➔ [Decode UTF-8] ➔ [Chunk & Embed] ➔ [Persist State] ➔ [201 Created]
```

1. **Upload Request**: The client dispatches a file via `multipart/form-data`.
2. **Pre-flight Checks**:
   * **Extension Validation**: Confirms the filename ends in an accepted extension (`.txt`, `.md`, `.docx`, `.pdf`); returns `400 Bad Request` (`"only docx,md,txt,pdf files are allowed"`) if invalid.
   * **Duplicate Detection**: Verifies the filename does not already exist in `store.documents`; returns `409 Conflict` if it does.
3. **Payload Parsing**: The upload is read asynchronously and decoded as UTF-8. A `UnicodeDecodeError` immediately yields `400 Bad Request` (`"File could not be parsed. Please upload a valid UTF-8 text file."`).
4. **Processing & Indexing (`store.add_document`)**:
   * Splits the text into sliding word-based windows using `chunk_size=15` and `overlap=3`.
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
5. **Agent Execution (`Runner.run`)** — governed by `AGENT_INSTRUCTIONS`:
   * **Case A: Small Talk / Greeting**
     * The agent answers directly without invoking any tool.
     * **Output**: `AskResponse(mode="direct", sources=[], answer="...")`
   * **Case B: Ambiguous / Contextual Query**
     * Detects unanchored pronouns or follow-up references (e.g., "Can I do that every day?").
     * Calls `reformulate_question_from_history` to produce a standalone query, then routes it to vector search.
   * **Case C: Standalone Domain Query**
     * Calls `search_vector_index(standalone_query, top_k=3)` directly.
     * The tool embeds the query, retrieves the top-3 candidates via `store.search()`, and filters out any chunk whose L2 distance exceeds `REFUSAL_DISTANCE`.
   * **Case D: Grounding & Synthesis**
     * **Valid Context Found**: The agent synthesizes an answer grounded exclusively in the retrieved chunks.
       * **Output**: `AskResponse(mode="rag", sources=[SourceCitation(...)], answer="...")`
     * **No Context Survives Threshold**: The tool returns a fixed refusal payload.
       * **Output**: `AskResponse(mode="refusal", sources=[], answer="I do not know based on the current knowledge base.")`
6. **Error Safeguards** (in `LLMClient.generate_answer`):
   * **`ModelBehaviorError`**: Structured-output/schema mismatches are caught and converted into a `refusal`-mode `AskResponse` instead of raising a `500`.
   * **`OpenAIError`**: Upstream connection drops or timeouts are caught and converted into a `refusal`-mode `AskResponse`.
7. **History Update**:
   * Appends `{"role": "user", "content": request.question}` to `chat_history`.
   * Appends `{"role": "assistant", "content": result.answer}` to `chat_history`.
8. **Client Response**: Serializes the `AskResponse` model into JSON and returns `200 OK`.

---

## 4. API Reference

| Method | Path         | Description                                              |
|--------|--------------|-----------------------------------------------------------|
| GET    | `/`          | Health/info summary — app name, version, document & chunk counts. |
| GET    | `/documents` | Lists indexed documents with their chunk counts.           |
| POST   | `/documents` | Uploads and indexes a `.txt`, `.md`, `.docx`, or `.pdf` file (`multipart/form-data`). |
| POST   | `/ask`       | Submits a question (`{"question": "..."}`) and receives a structured `AskResponse`. |

---

## 5. Configuration (Environment Variables)

| Variable          | Default                                                              | Purpose                                            |
|-------------------|-----------------------------------------------------------------------|-----------------------------------------------------|
| `GEMINI_API_KEY`  | *(required)*                                                          | API key for the Gemini OpenAI-compatible endpoint.  |
| `GEMINI_ENDPOINT` | `https://generativelanguage.googleapis.com/v1beta/openai/` (Docker)   | Base URL for the LLM client.                        |
| `GEMINI_MODEL`    | `gemini-3.6-flash` (Docker)                                           | Model name passed to the Agent.                     |
| `STORAGE_DIR`     | `<project_dir>/data` (local) / `/app/data` (Docker)                   | Directory for `records.json` and `index.faiss`.     |
| `REFUSAL_DISTANCE`| `1.4`                                                                 | Max L2 distance for a retrieved chunk to be considered relevant. |
| `HF_HOME`         | `/app/hf_cache` (Docker)                                              | Cache directory for the SentenceTransformer model.  |

Local development reads these from a `.env` file via `python-dotenv`.

---

## 6. Running the Project

### Locally
```bash
pip install -r requirements.txt
# create a .env file with GEMINI_API_KEY, GEMINI_ENDPOINT, GEMINI_MODEL
uvicorn rag_app:app --reload --port 8000
```

### With Docker
```bash
docker build -t rag-knowledge-assistant .

docker run -d \
  --name rag-assistant \
  -p 8001:8000 \
  -e GEMINI_API_KEY="" \
  -v /Users/kamleshsingh/Desktop/python-ai/session27_28/ai_knowledge_assistant/data:/app/data \
  rag-knowledge-assistant
```
The bind mount (`-v host_path:/app/data`) must match `STORAGE_DIR` so that `records.json` and `index.faiss` persist across container restarts. Swap the host path after `-v` for your own project's `data` directory, and set `GEMINI_API_KEY` to your actual key.

To stop and remove the container:
```bash
docker rm -f rag-assistant
```

To tail the container's logs:
```bash
docker logs -f rag-assistant
```

---
<img width="2560" height="1600" alt="Screenshot 2026-09-13 at 12 12 07 PM" src="https://github.com/user-attachments/assets/f3d64f1b-75db-4910-aaec-b8ca0a653796" />

---
<img width="2560" height="1600" alt="Screenshot 2026-09-13 at 12 16 31 PM" src="https://github.com/user-attachments/assets/c01ddb8a-c11e-42fa-9152-13f91a1017ea" />
