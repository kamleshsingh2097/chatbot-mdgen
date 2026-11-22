from dotenv import load_dotenv

# Load .env BEFORE the settings below are read, otherwise values such as REFUSAL_DISTANCE
# or RETRIEVAL_MODE written in .env would be ignored when running locally.
load_dotenv()

from sentence_transformers import SentenceTransformer
import numpy as np
import os
import faiss
import json
import threading
import functools
from pathlib import Path
from logger_config import get_logger
from hybrid import BM25Index, reciprocal_rank_fusion
from mdx_loader import LoadedDoc, load_docs_folder, parse_document

logger=get_logger(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Settings (all can be overridden with environment variables / .env)
# ---------------------------------------------------------------------------
# Vector side: max (squared) L2 distance for a chunk to count as relevant.
REFUSAL_DISTANCE = float(os.getenv("REFUSAL_DISTANCE", "1.4"))
# Keyword side: min BM25 score for a chunk to count as relevant. BM25 scores depend on corpus size,
# so tune this: raise it if unrelated questions still get answers, lower it if exact-keyword
# questions get refused.
BM25_MIN_SCORE = float(os.getenv("BM25_MIN_SCORE", "3.0"))
# hybrid = vector + BM25 fused with RRF | vector = FAISS only (old behaviour) | bm25 = keywords only
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid").lower()
RRF_K = int(os.getenv("RRF_K", "60"))
VECTOR_WEIGHT = float(os.getenv("VECTOR_WEIGHT", "1.0"))
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "1.0"))
# How many candidates each retriever contributes before fusion.
CANDIDATES = int(os.getenv("CANDIDATES", "20"))
# Chunk size in words. 120/20 suits documentation pages (the old 15/3 was far too small for them).
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "120"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "20"))
# Folder that contains docs/<portal>/... and static/img/<portal>/... from the MDX generator.
DOCUSAURUS_DIR = os.getenv("DOCUSAURUS_DIR", os.path.join(BASE_DIR, "docusaurus"))


def index_text(record):
    """
    The text that is embedded AND keyword-indexed for a chunk: page title + section heading + chunk text.
    Putting the title/heading in front means a chunk that only says "Click Save." still
    knows it belongs to "Users > Add a user".
    Old records (no title/section) simply fall back to their plain text.
    """
    head = ". ".join(p for p in (record.get("title", ""), record.get("section", "")) if p)
    return f"{head}\n{record['text']}" if head else record["text"]


def _locked(method):
    """FastAPI runs /sync in a worker thread while /ask can run at the same time. This makes
    add / remove / search take turns so a search never sees FAISS and records half-updated."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


class KnowledgeStore:
    def __init__(self, chunk_size=None, overlap=None, storage_dir=None, docusaurus_dir=None):
        self.chunk_size = chunk_size if chunk_size is not None else CHUNK_WORDS
        self.overlap = overlap if overlap is not None else CHUNK_OVERLAP
        # 1. Parameter passed directly, OR
        # 2. Environment variable from Docker (STORAGE_DIR=/app/data), OR
        # 3. Local development fallback
        if storage_dir is not None:
            self.storage_dir = storage_dir
        elif os.getenv("STORAGE_DIR"):
            self.storage_dir = os.getenv("STORAGE_DIR")
        else:
            self.storage_dir = os.path.join(BASE_DIR, "data")
        self.records_file = os.path.join(self.storage_dir, "records.json")
        self.index_file = os.path.join(self.storage_dir, "index.faiss")#it writes FAISS's binary format to whatever filename you provide.

        docusaurus_root = Path(docusaurus_dir or DOCUSAURUS_DIR)
        self.docs_root = docusaurus_root / "docs"
        self.static_root = docusaurus_root / "static"

    # 1. Local Run Fallback:
    # Without an argument or a STORAGE_DIR environment variable,
    # both the 'if' and 'elif' evaluate to False. The 'else' block
    # runs, resolving storage_dir to BASE_DIR/data and creating the
    # folder locally.

    # 2. Fallback Mechanism:
    # Whenever STORAGE_DIR is completely missing—whether running
    # locally or in Docker—the 'else' branch acts as the default
    # fallback to guarantee a valid directory path is always assigned.

        #-v /host/path:/app/data
        # The right-hand side (/app/data) breaks down like this:

        # /    -> is the system root.
        # app  -> is the folder at the root level—which is the exact
        # directory you designated as the working directory via WORKDIR
        # /app.
        # data -> is the folder directly inside that working directory.

        os.makedirs(self.storage_dir, exist_ok=True)
        self.index = None
        self.records = []
        self.documents = {}     # name -> number of chunks
        self.doc_meta = {}      # name -> {"hash", "portal", "title", "source"}  (used by sync)
        self.bm25 = BM25Index() # keyword index; position i here == position i in FAISS == records[i]
        self._lock = threading.RLock()
# Restore state on initialization
        self.load()

    def save(self):
        """Persist metadata and FAISS index to disk."""
        # 1. Save metadata (records and documents registry)
        os.makedirs(self.storage_dir, exist_ok=True)
        metadata = {
            "documents": self.documents,
            "doc_meta": self.doc_meta,
            "records": self.records,
        }
        with open(self.records_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f,  indent=2)

        # 2. Save FAISS index
        if self.index is not None:
            faiss.write_index(self.index, self.index_file)

        # The BM25 index is NOT saved: it is rebuilt from records.json at startup (fast, no embeddings needed).
        logger.info("Persisted %d chunks and FAISS index to %s", len(self.records), self.storage_dir)
#the index containing their embedding vectors was saved, e.g. in index.faiss

    def load(self,dimension=384):
        """Load state from disk on startup."""
        if os.path.exists(self.records_file):
            try:
                with open(self.records_file, "r", encoding="utf-8") as f:
                    metadata = json.load(f)
                    self.documents = metadata.get("documents", {})
                    self.doc_meta = metadata.get("doc_meta", {})
                    self.records = metadata.get("records", [])
                logger.info("Loaded metadata: %d documents, %d chunks", len(self.documents), len(self.records))
            except Exception as e:
                logger.error("Failed to load records from %s: %s", self.records_file, e)

        if os.path.exists(self.index_file):
            try:
                self.index = faiss.read_index(self.index_file)
                logger.info("Loaded FAISS index from %s (total vectors: %d)", self.index_file, self.index.ntotal)
            except Exception as e:
                self.index=faiss.IndexFlatL2(dimension)
                logger.error("Failed to load FAISS index from %s: %s", self.index_file, e)

        if self.index is not None and self.index.ntotal != len(self.records):
            logger.error(
                "FAISS index has %d vectors but records.json has %d chunks. They are out of sync: "
                "delete the data folder and re-ingest.", self.index.ntotal, len(self.records))

        self._rebuild_bm25()

    # ------------------------------------------------------------------
    # Keyword index helpers
    # ------------------------------------------------------------------
    def _rebuild_bm25(self):
        self.bm25 = BM25Index()
        for record in self.records:
            self.bm25.add(index_text(record))
        logger.info("BM25 index built over %d chunks", len(self.bm25))

    # ------------------------------------------------------------------
    # Adding documents
    # ------------------------------------------------------------------
    def _append_chunks(self, name, chunks, extras):
        """Embed `chunks` (list of {"text","section"}), add them to FAISS + BM25 + records. Does not save."""
        records = []
        for number, chunk in enumerate(chunks, start=1):
            record = {"document": name, "chunk_index": number, "text": chunk["text"]}
            if chunk.get("section"):
                record["section"] = chunk["section"]
            record.update({key: value for key, value in extras.items() if value})
            records.append(record)
        if not records:
            return 0

        vectors = embed_texts([index_text(r) for r in records])  # one batched call per document
        if self.index is None:
            self.index = faiss.IndexFlatL2(len(vectors[0]))
        self.index.add(np.array(vectors, dtype="float32"))
        for record in records:
            self.records.append(record)
            self.bm25.add(index_text(record))
        return len(records)

    def _add_loaded(self, doc: LoadedDoc, source="docusaurus"):
        added = self._append_chunks(
            doc.name,
            doc.chunks,
            {"portal": doc.portal, "title": doc.title, "category": doc.category, "images": doc.images},
        )
        self.documents[doc.name] = added
        self.doc_meta[doc.name] = {"hash": doc.content_hash, "portal": doc.portal, "title": doc.title, "source": source}
        return added

    @_locked
    def add_document(self, name, text, portal=None):
        """
        Add one document. .md/.mdx files are split by heading (see mdx_loader.py);
        anything else (.txt, ...) uses plain word windows as before.
        `portal` only matters for files that are not inside a portal folder.
        """
        if name.lower().endswith((".md", ".mdx")):
            doc = parse_document(name, text, self.chunk_size, self.overlap, portal=portal)
            added = self._add_loaded(doc, source="upload")
        else:
            chunks = [{"text": c, "section": ""} for c in chunk_text(text, self.chunk_size, self.overlap)]
            added = self._append_chunks(name, chunks, {"portal": (portal or "").lower()})
            self.documents[name] = added
            self.doc_meta[name] = {"portal": (portal or "").lower(), "title": name, "source": "upload"}
        logger.info("Indexed document '%s' into %d chunks", name, added)
        self.save()
        return added

    # ------------------------------------------------------------------
    # Removing documents / syncing with the docusaurus folder
    # ------------------------------------------------------------------
    def _remove_documents(self, names):
        """
        Drop every chunk of the given documents. FAISS IndexFlatL2 cannot delete one
        document in place, so we copy the vectors we keep into a new index (no re-embedding needed).
        """
        names = set(names)
        if not names:
            return
        if self.index is not None and self.index.ntotal != len(self.records):
            raise RuntimeError("FAISS index and records are out of sync; delete the data folder and re-ingest.")
        keep = [i for i, r in enumerate(self.records) if r["document"] not in names]
        if self.index is not None:
            dim = self.index.d
            total = self.index.ntotal
            vectors = self.index.reconstruct_n(0, total) if total else np.zeros((0, dim), dtype="float32")
            new_index = faiss.IndexFlatL2(dim)
            if keep:
                new_index.add(np.ascontiguousarray(vectors[keep], dtype="float32"))
            self.index = new_index
        self.records = [self.records[i] for i in keep]
        for name in names:
            self.documents.pop(name, None)
            self.doc_meta.pop(name, None)
        self._rebuild_bm25()

    @_locked
    def sync_docusaurus(self, docs_root=None):
        """
        Make the index match docusaurus/docs/<portal>/**.mdx:
          * new files      -> indexed
          * changed files  -> re-indexed (detected by content hash)
          * deleted files  -> removed
          * untouched files are skipped, so re-running this is cheap.
        Documents added through POST /documents (source == "upload") are never removed by a sync.
        """
        root = Path(docs_root) if docs_root else self.docs_root
        found = load_docs_folder(root, self.chunk_size, self.overlap)

        synced_before = {n for n, m in self.doc_meta.items() if m.get("source") == "docusaurus"}
        removed = synced_before - found.keys()
        new = {n for n in found if n not in self.documents}
        changed = {n for n in found if n in self.documents and self.doc_meta.get(n, {}).get("hash") != found[n].content_hash}

        self._remove_documents(removed | changed)
        for name in sorted(new | changed):
            self._add_loaded(found[name])
        if removed or new or changed:
            self.save()

        summary = {
            "added": len(new),
            "updated": len(changed),
            "removed": len(removed),
            "unchanged": len(found) - len(new) - len(changed),
            "total_documents": len(self.documents),
            "total_chunks": len(self.records),
        }
        logger.info("Docusaurus sync of %s: %s", root, summary)
        return summary

    # ------------------------------------------------------------------
    # Searching
    # ------------------------------------------------------------------
    def portals(self):
        return sorted({r.get("portal") for r in self.records if r.get("portal")})

    def _allowed_positions(self, portal):
        """Positions of the chunks that belong to `portal` (None = no filter)."""
        if not portal:
            return None
        return {i for i, r in enumerate(self.records) if r.get("portal", "") == portal}

    def _vector_candidates(self, query_vector, n, allowed):
        """[(position, squared L2 distance), ...] closest first. A flat index is brute force anyway,
        so with a portal filter we ask for every vector and keep the allowed ones."""
        total = self.index.ntotal
        k_search = total if allowed is not None else min(n, total)
        distances, positions = self.index.search(query_vector.reshape(1, -1), k_search)
        hits = []
        for dist, pos in zip(distances[0], positions[0]):
            pos = int(pos)
            if pos < 0 or (allowed is not None and pos not in allowed):
                continue
            hits.append((pos, float(dist)))
            if len(hits) >= n:
                break
        return hits

    def _distance_to(self, position, query_vector):
        """Squared L2 distance between the query and the stored vector at `position` (same unit FAISS reports)."""
        vector = np.asarray(self.index.reconstruct(int(position)), dtype="float32")
        return float(np.sum((vector - query_vector) ** 2))

    @_locked
    def search(self, question, k=3, portal=None, mode=None):
        """
        Hybrid retrieval.

            1. vector search  -> top N chunks by meaning        (FAISS)
            2. keyword search -> top N chunks by exact words    (BM25)
            3. Reciprocal Rank Fusion merges the two rankings   (see hybrid.py)
            4. return the best k, each with the signals that produced it

        Every result is the stored record plus:
            distance     squared L2 distance to the query (smaller = closer)
            bm25_score   keyword score (bigger = better, 0 = no shared word)
            rrf_score    fused score used for the final order
            retrieved_by ["vector"], ["bm25"] or both
        """
        mode = (mode or RETRIEVAL_MODE).lower()
        if self.index is None or not self.records:
            logger.warning("Search executed against an empty index.")
            return []
        allowed = self._allowed_positions(portal)
        if allowed is not None and not allowed:
            return []
        k = min(k, len(self.records))
        if k <= 0:
            return []

        n = max(CANDIDATES, k * 4)
        query_vector = np.array(embed_text(question), dtype="float32")

        vector_hits = self._vector_candidates(query_vector, n, allowed)
        bm25_top, bm25_all = self.bm25.search(question, n, allowed)

        rankings = {}
        if mode != "bm25":
            rankings["vector"] = [pos for pos, _ in vector_hits]
        if mode != "vector":
            rankings["bm25"] = [pos for pos, _ in bm25_top]
        fused = reciprocal_rank_fusion(
            rankings, k=RRF_K, weights={"vector": VECTOR_WEIGHT, "bm25": BM25_WEIGHT}
        )[:k]

        vector_dist = dict(vector_hits)
        vector_rank = {pos: r for r, (pos, _) in enumerate(vector_hits, start=1)}
        bm25_rank = {pos: r for r, (pos, _) in enumerate(bm25_top, start=1)}

        results = []
        for pos, rrf_score in fused:
            distance = vector_dist.get(pos)
            if distance is None:  # found only by BM25: still compute its true distance for the refusal check
                distance = self._distance_to(pos, query_vector)
            results.append(dict(
                self.records[pos],
                distance=round(distance, 3),
                bm25_score=round(bm25_all.get(pos, 0.0), 3),
                rrf_score=round(rrf_score, 5),
                retrieved_by=[name for name, ranks in (("vector", vector_rank), ("bm25", bm25_rank))
                              if name in rankings and pos in ranks],
            ))
        logger.info("search(%r, mode=%s, portal=%s): %s", question, mode, portal,
                    [(r["document"], r["chunk_index"], r["retrieved_by"], r["rrf_score"]) for r in results])
        return results

    def filter_relevant(self, results, mode=None):
        """
        Refusal gate. RRF scores are rank-based (a rank-1 chunk looks great even when the knowledge base has
        nothing relevant), so relevance is judged on the ORIGINAL signals:
            vector close enough (distance <= REFUSAL_DISTANCE)  OR  keyword match strong enough (bm25 >= BM25_MIN_SCORE)
        In "vector" / "bm25" mode only that one signal is used.
        """
        mode = (mode or RETRIEVAL_MODE).lower()

        def relevant(r):
            close = r["distance"] <= REFUSAL_DISTANCE
            keyword = r["bm25_score"] >= BM25_MIN_SCORE
            if mode == "vector":
                return close
            if mode == "bm25":
                return keyword
            return close or keyword

        return [r for r in results if relevant(r)]



class RagPipeline:
    """Retrieve -> filter -> build prompt -> generate -> cite.
    """

    def __init__(self, store):
        self.store = store
        from ai_client import LLMClient
        self.llm_client=LLMClient()

    async def answer(self, question, history, portal=None):
        history = history or []
        result=await self.llm_client.generate_answer(self.store,history,question,portal=portal)

        return result



try:
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    logger.info("SentenceTransformer model loaded successfully ")
except Exception as e:
    logger.critical("Failed to load SentenceTransformer model ")
    raise RuntimeError(f"Embedding model initialization failed: {e}") from e


def embed_text(text):
    """
    Create an embedding for text.

    Here we use the local SentenceTransformer model.
    """

    embedding = model.encode(text,normalize_embeddings=True)

    return embedding.tolist()


def embed_texts(texts):
    """Embed many texts in one batched call (much faster than calling embed_text in a loop)."""
    if not texts:
        return []
    embeddings = model.encode(list(texts), normalize_embeddings=True, batch_size=32)
    return embeddings.tolist()


def chunk_text(
    text,
    chunk_size=15,
    overlap=3
):
    """
    Split text into word chunks.

    Consecutive chunks share `overlap` words.
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):

        chunks.append(
            " ".join(
                words[
                    start:start + chunk_size
                ]
            )
        )
        start += chunk_size - overlap
    return chunks

#DOUBT CLEARED:
r'''
Bind Mount (-v <host_path>:<container_path>):
The container path after the colon must exactly match the path resolved
by self.storage_dir (/app/data).
If paths match, records.json and index.faiss persist on the host machine.
If paths differ, Docker mounts the wrong folder, Python writes to an
unmounted container layer, and all data is lost when the container stops.

Mounted Directory: When you pass -v /host/path:/app/data, Docker
replaces that specific folder path inside the container with a
direct pipeline to your computer's actual hard drive. Any write
operation bypasses the container's temporary layer and lands safely
on your host machine.
'''
# class VectorIndex:
#     """
#     FAISS IndexFlatL2 when available.

#     It performs exact L2 similarity search.
#     """

#     def __init__(self, dimension):
#         self.dimension = dimension
#         self.count = 0
#         # Create FAISS IndexFlatL2.
#         self.index = faiss.IndexFlatL2(
#             dimension
#         )

#     def add(self, vector):
#         """
#         Add one embedding to the FAISS index.
#         """
#         self.index.add(
#             np.array(
#                 [vector],
#                 dtype="float32"
#             )
#         )
#         self.count += 1


#     def search(self, query, k):
#         """
#         Return the Top-K closest vectors.
#         """
#         k = min(
#             k,
#             self.count
#         )
#         if k == 0:
#             return [], []
#         distances, positions = (
#             self.index.search(
#                 np.array(
#                     [query],
#                     dtype="float32"
#                 ),
#                 k
#             )
#         )
#         return (
#             [
#                 float(d)
#                 for d in distances[0]
#             ],
#             [
#                 int(p)
#                 for p in positions[0]
#             ]
#         )
