
from sentence_transformers import SentenceTransformer
import numpy as np
import os
import faiss
import json
from logger_config import get_logger

logger=get_logger(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

REFUSAL_DISTANCE = float(os.getenv("REFUSAL_DISTANCE", "1.4")) 

class KnowledgeStore: 
    def __init__(self, chunk_size=15, overlap=3, storage_dir=None): 
        self.chunk_size = chunk_size 
        self.overlap = overlap 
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
        self.documents = {}     
# Restore state on initialization
        self.load()

    def save(self):
        """Persist metadata and FAISS index to disk."""
        # 1. Save metadata (records and documents registry)
        os.makedirs(self.storage_dir, exist_ok=True)
        metadata = {
            "documents": self.documents,
            "records": self.records,
        }
        with open(self.records_file, "w" ) as f:
            json.dump(metadata, f,  indent=2)

        # 2. Save FAISS index
        if self.index is not None:
            faiss.write_index(self.index, self.index_file)

        logger.info("Persisted %d chunks and FAISS index to %s", len(self.records), self.storage_dir)
#the index containing their embedding vectors was saved, e.g. in index.faiss

    def load(self,dimension=384):
        """Load state from disk on startup."""
        if os.path.exists(self.records_file):
            try:
                with open(self.records_file, "r", encoding="utf-8") as f:
                    metadata = json.load(f)
                    self.documents = metadata.get("documents", {})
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

 
    def add_document(self, name, text): 
        added = 0 
        # print(chunk_text(text, self.chunk_size, self.overlap))
        for number, chunk in enumerate(chunk_text(text, self.chunk_size, self.overlap),start=1): 

            vector = embed_text(chunk) 
            if self.index is None:
                self.index = faiss.IndexFlatL2(len(vector))
            self.index.add(
            np.array(
                [vector],
                dtype="float32"))

 
            self.records.append({"document": name, "chunk_index": number, "text": chunk})
            added += 1 
        self.documents[name] = added 
        logger.info("Indexed document '%s' into %d chunks", name, added)
        self.save()
        return added 
 
    def search(self, question, k=3): 
        if self.index is None: 
            logger.warning("Search executed against an empty index.")
            return [] 
        k = min(k,len(self.records))
        if k == 0:
            return []
        distances, positions = (
            self.index.search(
                np.array(
                    [embed_text(question)],
                    dtype="float32"),k))
        return [dict(self.records[int(pos)], distance=round(float(dist), 3)) 
                for dist, pos in zip(distances[0], positions[0])] 
 
 

class RagPipeline: 
    """Retrieve -> filter -> build prompt -> generate -> cite. 
    """ 
 
    def __init__(self, store): 
        self.store = store 
        from ai_client import LLMClient
        self.llm_client=LLMClient()
 
    async def answer(self, question, history): 
        history = history or []
        result=await self.llm_client.generate_answer(self.store,history,question)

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

