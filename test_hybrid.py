"""
Offline tests for the hybrid (vector + BM25 + RRF) upgrade and the docusaurus ingestion.

Run:   python test_hybrid.py          (no pytest needed)   or   python -m pytest test_hybrid.py

* The embedding model is replaced by a tiny deterministic fake, so nothing is downloaded and no API key is used.
* faiss and google-genai are replaced by stand-ins ONLY if they are not installed. When the real faiss is
  installed it is used, which also checks that the FAISS calls in store.py are valid.
* The Gemini API is never called: tests script the model's replies (function calls / text) themselves.
"""

import asyncio
import os
import sys
import tempfile
import types
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# Stand-ins (installed before store.py / ai_client.py are imported)
# ---------------------------------------------------------------------------
class FakeSentenceTransformer:
    """Bag-of-words hashing embedder: same words -> close vectors. Deterministic and offline."""
    DIM = 128

    def __init__(self, *args, **kwargs):
        pass

    def _one(self, text):
        vec = np.zeros(self.DIM, dtype="float32")
        import re
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            vec[zlib.crc32(tok.encode()) % self.DIM] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def encode(self, texts, normalize_embeddings=True, batch_size=32):
        if isinstance(texts, str):
            return self._one(texts)
        return np.array([self._one(t) for t in texts], dtype="float32")


_st = types.ModuleType("sentence_transformers")
_st.SentenceTransformer = FakeSentenceTransformer
sys.modules["sentence_transformers"] = _st

try:
    import faiss  # noqa: F401
except ImportError:
    class _IndexFlatL2:
        def __init__(self, d):
            self.d = d
            self._x = np.zeros((0, d), dtype="float32")

        @property
        def ntotal(self):
            return len(self._x)

        def add(self, x):
            self._x = np.vstack([self._x, np.asarray(x, dtype="float32")])

        def search(self, q, k):
            q = np.asarray(q, dtype="float32")
            dist = ((self._x[None, :, :] - q[:, None, :]) ** 2).sum(-1)
            order = np.argsort(dist, axis=1, kind="stable")[:, :k]
            return np.take_along_axis(dist, order, 1), order

        def reconstruct(self, i):
            return self._x[i].copy()

        def reconstruct_n(self, i0, n):
            return self._x[i0:i0 + n].copy()

    def _write_index(index, path):
        with open(path, "wb") as f:
            np.save(f, index._x)

    def _read_index(path):
        with open(path, "rb") as f:
            x = np.load(f)
        index = _IndexFlatL2(x.shape[1])
        index.add(x)
        return index

    _f = types.ModuleType("faiss")
    _f.IndexFlatL2 = _IndexFlatL2
    _f.write_index = _write_index
    _f.read_index = _read_index
    sys.modules["faiss"] = _f

STUBBED_GENAI = False
try:
    from google import genai  # noqa: F401
    from google.genai import types as _gtypes, errors as _gerrors  # noqa: F401
except ImportError:
    STUBBED_GENAI = True

    class _Obj:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class _Part(_Obj):
        @classmethod
        def from_text(cls, text):
            return cls(text=text)

        @classmethod
        def from_function_response(cls, *, name, response):
            return cls(function_response=types.SimpleNamespace(name=name, response=response))

    class _APIError(Exception):
        code = None

    class _Client:
        def __init__(self, api_key=None, http_options=None):
            self.aio = types.SimpleNamespace(models=types.SimpleNamespace(generate_content=None))

    _types = types.ModuleType("google.genai.types")
    for _name in ("HttpOptions", "GenerateContentConfig", "AutomaticFunctionCallingConfig", "Tool",
                  "FunctionDeclaration", "Schema", "Content"):
        setattr(_types, _name, _Obj)
    _types.Part = _Part
    _types.Type = types.SimpleNamespace(OBJECT="OBJECT", STRING="STRING")
    _errors = types.ModuleType("google.genai.errors")
    _errors.APIError = _APIError
    _genai = types.ModuleType("google.genai")
    _genai.Client = _Client
    _genai.types = _types
    _genai.errors = _errors
    try:
        import google as _google
    except ImportError:
        _google = types.ModuleType("google")
        sys.modules["google"] = _google
    _google.genai = _genai
    sys.modules["google.genai"] = _genai
    sys.modules["google.genai.types"] = _types
    sys.modules["google.genai.errors"] = _errors

import hybrid  # noqa: E402
import mdx_loader  # noqa: E402
import store as store_module  # noqa: E402
from store import KnowledgeStore  # noqa: E402

# deterministic thresholds for the tests
store_module.REFUSAL_DISTANCE = 1.4
store_module.BM25_MIN_SCORE = 1.5


# ---------------------------------------------------------------------------
# Sample docusaurus tree (same shape the MDX generator writes)
# ---------------------------------------------------------------------------
SAMPLE = {
    "admin/index.mdx": '''---
id: "welcome"
title: "Welcome to Admin Documentation"
sidebar_position: 0
description: "Documentation home."
---

Admin Documentation brings user management and notifications into one portal for administrators.

## Start here

- [Reset password](./getting-started/reset-password.mdx)
''',
    "admin/getting-started/reset-password.mdx": '''---
id: "reset-password"
title: "Reset password"
sidebar_position: 2
description: "Reset the admin account password."
---

Use the **Forgot password** link on the sign-in page to reset your admin password.

![Reset password](/img/admin/reset-password.png)

## Forgotten password

1. Open the sign-in page and select **Forgot password?**
2. Enter your **Email Address**.
3. Select **Send reset link**. An email arrives within a few minutes and the link expires after one hour.

## Form fields

| Field | Type | Required |
| :--- | :--- | :--- |
| **Email Address** | `email` | `True` |
''',
    "client/getting-started/reset-password.mdx": '''---
id: "reset-password"
title: "Reset password"
sidebar_position: 2
description: "Reset a client account password."
---

Client users reset a forgotten password from the client sign-in page using the **Reset it** option.

## Forgotten password

Enter the **Work Email** of your account and a reset message is sent. Ask your company administrator if you no longer
have access to that mailbox.
''',
    "public/explore/pricing.mdx": '''---
id: "pricing"
title: "Pricing"
sidebar_position: 1
description: "Plans."
---

Compare the subscription plans available on the public website and choose the **Request a quote** button for enterprise pricing.
''',
    "admin/developer-docs/apis/liferay-api/users.mdx": '''---
id: "users"
title: "Users"
sidebar_position: 1
description: "Users API."
---

| Property | Value |
| :--- | :--- |
| Endpoints | 2 |

## Architecture

```mermaid
flowchart TD
    A[Caller] --> B[API]
```

## Endpoints

### GET `/o/headless-admin-user/v1.0/users/{userId}`

Returns one user account by its numeric identifier. Requires the **Administrator** role.

```json
{"id": 1, "emailAddress": "someone@example.com"}
```
''',
}


def make_site(root: Path) -> Path:
    docusaurus = root / "docusaurus"
    for rel, content in SAMPLE.items():
        path = docusaurus / "docs" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    img = docusaurus / "static" / "img" / "admin" / "reset-password.png"
    img.parent.mkdir(parents=True, exist_ok=True)
    img.write_bytes(b"\x89PNG\r\n")
    return docusaurus


def new_store(tmp: str) -> KnowledgeStore:
    docusaurus = make_site(Path(tmp)) if not (Path(tmp) / "docusaurus").exists() else Path(tmp) / "docusaurus"
    return KnowledgeStore(storage_dir=str(Path(tmp) / "data"), docusaurus_dir=str(docusaurus))


def assert_aligned(store):
    """records, FAISS vectors and BM25 documents must always be the same length / order."""
    assert store.index.ntotal == len(store.records) == len(store.bm25), (
        store.index.ntotal, len(store.records), len(store.bm25))


# ---------------------------------------------------------------------------
# hybrid.py
# ---------------------------------------------------------------------------
def test_tokenizer_stems_and_drops_stopwords():
    assert hybrid.tokenize("How do I reset the Notifications?") == ["reset", "notification"]
    assert hybrid.tokenize("signing in / sign-in") == ["sign", "sign"]  # "in" is a stop-word


def test_bm25_prefers_rare_exact_term():
    bm = hybrid.BM25Index()
    bm.add("the user list page shows users")
    bm.add("the CAGE code field is shown on the company page")
    bm.add("the user can open the company page")
    top, all_scores = bm.search("what is the CAGE code", k=3)
    assert top[0][0] == 1 and top[0][1] > 0
    assert 0 not in all_scores  # no shared term -> not scored at all
    only, _ = bm.search("company page", k=3, allowed={2})
    assert [d for d, _ in only] == [2]


def test_rrf_known_values():
    fused = hybrid.reciprocal_rank_fusion({"vector": [1, 2, 3], "bm25": [3, 1, 4]}, k=60)
    ids = [d for d, _ in fused]
    assert ids == [1, 3, 2, 4]
    scores = dict(fused)
    assert abs(scores[1] - (1 / 61 + 1 / 62)) < 1e-12
    assert abs(scores[3] - (1 / 63 + 1 / 61)) < 1e-12
    assert abs(scores[2] - 1 / 62) < 1e-12


def test_rrf_weights_and_single_list():
    fused = hybrid.reciprocal_rank_fusion({"a": [1, 2], "b": [2, 1]}, k=60, weights={"a": 1.0, "b": 3.0})
    assert fused[0][0] == 2  # the heavier retriever wins the tie
    assert [d for d, _ in hybrid.reciprocal_rank_fusion({"a": [5, 4, 9]})] == [5, 4, 9]
    assert hybrid.reciprocal_rank_fusion({}) == []


# ---------------------------------------------------------------------------
# mdx_loader.py
# ---------------------------------------------------------------------------
def test_parse_document_cleans_mdx():
    doc = mdx_loader.parse_document("admin/developer-docs/apis/liferay-api/users.mdx",
                                    SAMPLE["admin/developer-docs/apis/liferay-api/users.mdx"], 120, 20)
    assert doc.portal == "admin" and doc.category == "developer-docs/apis/liferay-api"
    assert doc.title == "Users"
    text = "\n".join(c["text"] for c in doc.chunks)
    assert "flowchart" not in text and "```" not in text      # mermaid dropped, fences removed
    assert "{userId}" in text and "`" not in text             # braces kept, backticks removed
    assert "Property; Value" in text and ":---" not in text   # table flattened
    # this page is tiny, so the endpoint's small section is merged into the chunk before it,
    # with its heading kept inline as "GET /o/...: text"
    assert "GET /o/headless-admin-user/v1.0/users/{userId}: Returns one user account" in text


def test_heading_breadcrumb_on_larger_sections():
    filler = " ".join(f"detail{i}" for i in range(40))
    mdx = f"## Endpoints\n\n### GET /users\n\n{filler}\n\n### POST /users\n\n{filler}\n"
    doc = mdx_loader.parse_document("admin/api/users.mdx", mdx, 120, 20)
    assert [c["section"] for c in doc.chunks] == ["Endpoints > GET /users", "Endpoints > POST /users"]


def test_parse_document_images_links_and_frontmatter():
    doc = mdx_loader.parse_document("admin/getting-started/reset-password.mdx",
                                    SAMPLE["admin/getting-started/reset-password.mdx"], 120, 20)
    assert doc.images == ["/img/admin/reset-password.png"]
    assert doc.description == "Reset the admin account password."
    assert "reset-password.png" not in "\n".join(c["text"] for c in doc.chunks)
    welcome = mdx_loader.parse_document("admin/index.mdx", SAMPLE["admin/index.mdx"], 120, 20)
    assert "Reset password" in "\n".join(c["text"] for c in welcome.chunks)
    assert ".mdx" not in "\n".join(c["text"] for c in welcome.chunks)  # link target removed, label kept


def test_windows_overlap_and_no_pure_overlap_tail():
    words = [f"w{i}" for i in range(300)]
    windows = mdx_loader._word_windows(" ".join(words), 120, 20)
    assert [len(w.split()) for w in windows] == [120, 120, 100]
    assert windows[1].split()[:20] == windows[0].split()[-20:]
    assert len(mdx_loader._word_windows(" ".join(words[:50]), 120, 20)) == 1


def test_resolve_image_urls():
    with tempfile.TemporaryDirectory() as tmp:
        static = make_site(Path(tmp)) / "static"
        urls = mdx_loader.resolve_image_urls(["/img/admin/reset-password.png", "/img/admin/missing.png",
                                              "../../etc/passwd", "https://x.test/a.png"], static)
        assert urls == ["/static/img/admin/reset-password.png", "https://x.test/a.png"]


# ---------------------------------------------------------------------------
# store.py
# ---------------------------------------------------------------------------
def test_sync_search_portal_and_incremental_updates():
    with tempfile.TemporaryDirectory() as tmp:
        store = new_store(tmp)
        first = store.sync_docusaurus()
        assert first["added"] == len(SAMPLE) and first["updated"] == first["removed"] == 0
        assert_aligned(store)
        assert store.portals() == ["admin", "client", "public"]
        # same file name in two portals must stay two different documents
        assert "admin/getting-started/reset-password.mdx" in store.documents
        assert "client/getting-started/reset-password.mdx" in store.documents

        # nothing changed -> nothing re-embedded
        again = store.sync_docusaurus()
        assert again["added"] == again["updated"] == again["removed"] == 0 and again["unchanged"] == len(SAMPLE)

        # portal filter
        hits = store.search("how do I reset my password", k=5, portal="client")
        assert hits and all(h["portal"] == "client" for h in hits)
        # hybrid result carries every signal
        top = store.search("reset password link expires", k=3)[0]
        assert top["document"].endswith("reset-password.mdx")
        assert {"distance", "bm25_score", "rrf_score", "retrieved_by", "images"} <= top.keys()

        # edit one file, delete one file
        docs = Path(tmp) / "docusaurus" / "docs"
        p = docs / "public/explore/pricing.mdx"
        p.write_text(p.read_text(encoding="utf-8") + "\nEnterprise plans include a dedicated success manager.\n", encoding="utf-8")
        (docs / "client/getting-started/reset-password.mdx").unlink()
        third = store.sync_docusaurus()
        assert third["updated"] == 1 and third["removed"] == 1 and third["added"] == 0
        assert_aligned(store)
        assert "client" not in store.portals()
        hit = store.search("dedicated success manager", k=1)[0]
        assert hit["document"] == "public/explore/pricing.mdx" and "bm25" in hit["retrieved_by"]


def test_bm25_only_hit_gets_a_real_distance_and_gate_logic():
    with tempfile.TemporaryDirectory() as tmp:
        store = new_store(tmp)
        store.sync_docusaurus()
        results = store.search("headless-admin-user userId", k=3)
        assert results and results[0]["document"].endswith("users.mdx")
        assert all(isinstance(r["distance"], float) for r in results)
        # exact-keyword question passes through the BM25 side of the gate
        assert store.filter_relevant(results[:1])
        # unrelated question: no word overlap and far away -> refused
        nonsense = store.search("quantum flux capacitor banana", k=3)
        assert store.filter_relevant(nonsense) == []
        # mode switches
        assert all(r["retrieved_by"] == ["vector"] for r in store.search("reset password", k=3, mode="vector"))
        assert all(r["retrieved_by"] == ["bm25"] for r in store.search("reset password", k=3, mode="bm25"))


def test_persistence_and_old_records_without_new_fields():
    with tempfile.TemporaryDirectory() as tmp:
        store = new_store(tmp)
        store.sync_docusaurus()
        reloaded = new_store(tmp)
        assert len(reloaded.records) == len(store.records) and len(reloaded.bm25) == len(store.records)
        assert reloaded.doc_meta == store.doc_meta
        assert_aligned(reloaded)
        # a pre-upgrade store: plain records with only document / chunk_index / text
        old = KnowledgeStore(storage_dir=str(Path(tmp) / "old"), docusaurus_dir=str(Path(tmp) / "none"))
        added = old.add_document("notes.txt", "Employees may work remotely three days per week. " * 10)
        assert added > 0
        assert old.search("remote work policy", k=1)[0]["document"] == "notes.txt"
        assert_aligned(old)


def test_upload_markdown_with_portal():
    with tempfile.TemporaryDirectory() as tmp:
        store = new_store(tmp)
        store.add_document("guide.md", "# Billing\n\nInvoices are emailed on the first day of each month.", portal="Client")
        hit = store.search("when are invoices emailed", k=1, portal="client")[0]
        assert hit["document"] == "guide.md" and hit["portal"] == "client"


# ---------------------------------------------------------------------------
# ai_client.py (Google GenAI SDK). The model's replies are scripted, Gemini is never called.
# ---------------------------------------------------------------------------
os.environ.setdefault("GEMINI_API_KEY", "test-key")


def fake_response(text=None, calls=None, tokens=(10, 5, 15)):
    """What client.aio.models.generate_content returns: either tool calls or text."""
    function_calls = [types.SimpleNamespace(name=n, args=a) for n, a in (calls or [])]
    return types.SimpleNamespace(
        function_calls=function_calls or None,
        text=text,
        candidates=[types.SimpleNamespace(content=types.SimpleNamespace(role="model", parts=["model turn"]))],
        usage_metadata=types.SimpleNamespace(
            prompt_token_count=tokens[0], candidates_token_count=tokens[1], total_token_count=tokens[2]),
    )


def make_llm(replies):
    """LLMClient whose Gemini client replays `replies` in order (a reply may be an Exception to raise)."""
    import ai_client
    llm = ai_client.LLMClient()
    seen = []  # one entry per call to Gemini: (contents snapshot, config)

    async def generate_content(model, contents, config):
        seen.append((list(contents), config))
        reply = replies[min(len(seen) - 1, len(replies) - 1)]
        if isinstance(reply, Exception):
            raise reply
        return reply

    llm.client = types.SimpleNamespace(aio=types.SimpleNamespace(models=types.SimpleNamespace(generate_content=generate_content)))
    return llm, seen


def test_tool_declarations():
    import ai_client
    tool = ai_client.build_tool_declaration(ai_client.make_contextualize_tool(),
                                            ai_client.make_search_tool(None, None, ai_client.SearchTracker()))
    names = [d.name for d in tool.function_declarations]
    assert names == ["reformulate_question_from_history", "search_knowledge_base"]
    assert all(d.description for d in tool.function_declarations)


def test_search_tool_and_tracker():
    import ai_client
    with tempfile.TemporaryDirectory() as tmp:
        store = new_store(tmp)
        store.sync_docusaurus()
        tracker = ai_client.SearchTracker()
        tool = ai_client.make_search_tool(store, "admin", tracker)
        out = tool("how do I reset my password")
        assert isinstance(out, list) and out
        assert all(o["portal"] == "admin" for o in out) and all("text" in o for o in out)  # full text, admin only
        assert tracker.searches == 1 and len(tracker.chunks) == len(out)
        tool("how do I reset my password")  # same chunks again must not duplicate
        assert tracker.searches == 2 and len(tracker.chunks) == len(out)
        refused = tool("quantum flux capacitor banana")
        assert refused == {"answer": ai_client.REFUSAL_ANSWER, "sources": []}
        sources = ai_client.build_sources(store, tracker.chunks)
        assert any(s.images == ["/static/img/admin/reset-password.png"] for s in sources)


def test_rag_flow_with_function_call_round_trip():
    import ai_client
    with tempfile.TemporaryDirectory() as tmp:
        store = new_store(tmp)
        store.sync_docusaurus()
        llm, seen = make_llm([
            fake_response(calls=[("search_knowledge_base", {"standalone_query": "how do I reset my password"})]),
            fake_response(text="Use the Forgot password link."),
        ])
        history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "earlier answer"}]
        res = asyncio.run(llm.generate_answer(store, history, "how do I reset my password", portal="admin"))
        assert res.mode == "rag" and res.answer == "Use the Forgot password link."
        assert res.question == "how do I reset my password"
        assert res.sources and all(s.portal == "admin" for s in res.sources)
        assert any(s.images for s in res.sources)
        assert len(seen) == 2
        # first request: prompt contains the history, system prompt is set, SDK auto-calling is switched off
        first_contents, config = seen[0]
        assert "Assistant: earlier answer" in first_contents[0].parts[0].text
        assert "documentation assistant" in config.system_instruction
        assert config.automatic_function_calling.disable is True
        # second request: the model's turn and our function response were appended, in that order
        second_contents, _ = seen[1]
        assert len(second_contents) == 3
        fr = second_contents[2].parts[0].function_response
        assert fr.name == "search_knowledge_base" and "text" in fr.response["result"][0]


def test_small_talk_is_direct():
    llm, _ = make_llm([fake_response(text="Hello! How can I help?")])
    res = asyncio.run(llm.generate_answer(None, [], "hi"))
    assert res.mode == "direct" and res.sources == [] and res.answer == "Hello! How can I help?"


def test_nothing_relevant_forces_refusal_even_if_model_makes_up_an_answer():
    import ai_client
    with tempfile.TemporaryDirectory() as tmp:
        store = new_store(tmp)
        store.sync_docusaurus()
        llm, seen = make_llm([
            fake_response(calls=[("search_knowledge_base", {"standalone_query": "quantum flux capacitor banana"})]),
            fake_response(text="The flux capacitor needs 1.21 gigawatts."),
        ])
        res = asyncio.run(llm.generate_answer(store, [], "quantum flux capacitor banana"))
        assert res.mode == "refusal" and res.answer == ai_client.REFUSAL_ANSWER and res.sources == []


def test_model_refusal_text_is_a_refusal():
    import ai_client
    llm, _ = make_llm([fake_response(text=ai_client.REFUSAL_ANSWER)])
    res = asyncio.run(llm.generate_answer(None, [], "something"))
    assert res.mode == "refusal" and res.sources == []


def test_api_error_gives_friendly_message():
    import ai_client

    class Boom(ai_client.errors.APIError):
        def __init__(self):
            Exception.__init__(self, "boom")
            self.code = 503

    llm, _ = make_llm([Boom()])
    res = asyncio.run(llm.generate_answer(None, [], "anything"))
    assert res.mode == "refusal" and res.answer == ai_client.UPSTREAM_ERROR_ANSWER


def test_failing_and_unknown_tools_do_not_crash_the_request():
    with tempfile.TemporaryDirectory() as tmp:
        store = new_store(tmp)
        store.sync_docusaurus()
        llm, seen = make_llm([
            fake_response(calls=[("nope", {}), ("search_knowledge_base", {})]),  # unknown tool + missing argument
            fake_response(text="Sorry, I could not look that up."),
        ])
        res = asyncio.run(llm.generate_answer(store, [], "anything"))
        assert res.answer == "Sorry, I could not look that up."
        parts = seen[1][0][2].parts
        assert len(parts) == 2 and all("error" in p.function_response.response["result"] for p in parts)


def test_empty_text_and_runaway_tool_loop():
    import ai_client
    llm, _ = make_llm([fake_response(text="")])
    res = asyncio.run(llm.generate_answer(None, [], "x"))
    assert res.answer == ai_client.EMPTY_ANSWER and res.mode == "refusal"

    loop = fake_response(calls=[("reformulate_question_from_history", {"standalone_question": "again"})])
    llm, seen = make_llm([loop])  # the model asks for a tool forever
    res = asyncio.run(llm.generate_answer(None, [], "x"))
    assert len(seen) == ai_client.MAX_TOOL_ROUNDS + 1  # stops after the limit instead of looping forever
    assert res.answer == ai_client.EMPTY_ANSWER


if __name__ == "__main__":
    failed = 0
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            import traceback
            print(f"FAIL  {name}: {exc!r}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
