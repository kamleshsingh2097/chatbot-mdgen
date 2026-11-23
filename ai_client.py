import os
import inspect
from dotenv import load_dotenv
from google import genai
from google.genai import types, errors
from models import AskApiResponse,RetrievedSource
from store import KnowledgeStore
from mdx_loader import resolve_image_urls
from logger_config import get_logger

logger=get_logger(__name__)

# Number of chunks the search tool returns to the model (store.py already loaded .env above).
TOP_K = int(os.getenv("TOP_K", "4"))
# Safety limit: how many times the model may call tools before it has to answer.
MAX_TOOL_ROUNDS = 4
DEFAULT_MODEL = "gemini-3.6-flash"


def snippet_of(text, limit=12):
    words = text.split()
    if len(words) <= limit:
        return " ".join(words)
    return " ".join(words[:limit]) + " ..."



AGENT_INSTRUCTIONS = """
You are a documentation assistant for the product's Admin, Client and Public portals.

1. ROUTING:
- Respond to greetings and small talk directly without calling tools.
- If a question depends on chat history (e.g., uses pronouns like "it", "they"), first call `reformulate_question_from_history`, then call `search_knowledge_base`.
- If the question is already standalone, call `search_knowledge_base` directly.
- Keep exact names from the user's question in the search query (page names, button labels, field names, API paths, codes). The search combines meaning-based and exact-keyword matching, so exact terms help.

Example:
History: "What is the remote work policy?"
Input: "Can I do it every day?"
Query: "Can employees work remotely every day?"

2. RULES:
- Answer using ONLY the retrieved chunks.
- Each chunk has a `portal` (admin, client or public), a page `title` and a `section`. If the answer differs between portals, say which portal each part applies to.
- For how-to questions, give the steps as a short numbered list and keep button and field names exactly as written in the chunk.
- If context is missing, insufficient, or no chunks match, answer exactly: "I do not know based on the current knowledge base."

3. OUTPUT:
- Reply with the final answer text only (plain text or simple markdown). Do not output JSON.
- Do not write a list of sources. The server attaches the exact citations itself.
"""



# RAG prompt template
RAG_CONTEXT_TEMPLATE = """You are an AI knowledge assistant.
Answer the user's question using the search tools provided.

Conversation History:
```
{history}
```
Question:
```
{question}
```
Answer:"""


# Fixed refusal answer
REFUSAL_ANSWER = (
    "I do not know based on the current knowledge base."
)
EMPTY_ANSWER = "I could not generate an answer right now. Please try again."
UPSTREAM_ERROR_ANSWER = "Upstream knowledge service is temporarily unavailable. Please try again shortly."


# ============================================================
# BUILD PROMPT
# ============================================================
def build_history(history):
    """
    Format conversation turns into a readable transcript.
    Assumes history is a list of dicts: [{'role': 'user'|'assistant', 'content': '...'}]
    """
    if not history:
        return "No prior conversation history."

    lines = []
    for turn in history:
        role = "User" if turn.get("role") == "user" else "Assistant"
        lines.append(f"{role}: {turn.get('content', '').strip()}")

    return "\n".join(lines)

def build_prompt(question, history):
    """
    Insert the retrieved chunks and question
    into the RAG prompt template.
    """

    return RAG_CONTEXT_TEMPLATE.format(
        question=question,
        history=build_history(history)

    )


# ============================================================
# TOOLS
# ============================================================
r'''
The model can only fill in the arguments of a tool (for example the search query).
Internal dependencies such as the store or the portal filter are NOT arguments: make_search_tool
captures them in a closure, so the model can never change them.

With the google-genai SDK a tool has two parts:
  1. a plain Python function that we run ourselves, and
  2. a declaration (name + description + parameter schema) that tells Gemini the tool exists.
The model answers with a "function call" (tool name + arguments); we run the function, send the
result back, and repeat until the model replies with normal text (see LLMClient._chat_with_tools).
'''
class SearchTracker:
    """Remembers what the search tool did during ONE request."""

    def __init__(self):
        self.searches = 0   # how many times the model called the search tool
        self.chunks = []    # relevant chunks the tool returned (no duplicates); they become the citations


def make_contextualize_tool():
    def reformulate_question_from_history(standalone_question: str) -> str:
        """
        Use this tool ONLY when the user's latest question depends on previous conversation history.

        DO NOT USE this tool if:
        - The question is already clear, complete, and self-contained (e.g., "What is the annual leave policy?").
        - The answer can be found directly from the current context without needing clarification.

        USE THIS TOOL ONLY WHEN:
        - The user asks an ambiguous follow-up referencing prior conversation (e.g., using pronouns
          like "it", "they", "that policy", or relative phrases like "what about the second option?").
        """
        logger.info("Reformulated question: %s", standalone_question)
        # Returns the resolved standalone question back to the model
        return standalone_question

    return reformulate_question_from_history



def make_search_tool(store: KnowledgeStore, portal, tracker: SearchTracker):
    """
    Builds the search tool for ONE request.

    store   : the KnowledgeStore (hidden from the LLM, which only sees the argument below)
    portal  : optional portal filter from the API request (admin / client / public). The LLM cannot change it.
    tracker : the tool records here that it was called and which chunks it really returned. After the model
              finishes, those chunks become the citations, so sources can never be invented or mis-copied by the LLM.
    """
    def search_knowledge_base(standalone_query: str):
        """
        Search the documentation (hybrid: meaning-based vector search + exact-keyword BM25, merged with
        Reciprocal Rank Fusion) using a complete, standalone question.

        STRICT USAGE CONDITIONS:
        - ONLY run this tool if the user query is completely standalone and self-contained
          (i.e., it mentions specific subjects, pages, or topics without relying on pronouns).
        - If the question contains ambiguous pronouns or references to previous turns
          (e.g., 'what about that?', 'how long does it take?'), DO NOT run this tool directly;
          reformulate the question first or use the context provided.
        - DO NOT run this tool if the answer is already clear from the existing chunks.
        """
        tracker.searches += 1
        retrieved = store.search(standalone_query, k=TOP_K, portal=portal)
        relevant = store.filter_relevant(retrieved)
        logger.info("Retrieved %d chunks, %d passed the relevance gate", len(retrieved), len(relevant))

        if not relevant:
            return {"answer": REFUSAL_ANSWER, "sources": []}

        known = {(c["document"], c["chunk_index"]) for c in tracker.chunks}
        for chunk in relevant:
            if (chunk["document"], chunk["chunk_index"]) not in known:
                tracker.chunks.append(chunk)

        # The LLM must see the FULL chunk text (not just a snippet) to be able to answer from it.
        return [
            {
                "portal": chunk.get("portal", ""),
                "title": chunk.get("title", chunk["document"]),
                "section": chunk.get("section", ""),
                "document": chunk["document"],
                "chunk_index": chunk["chunk_index"],
                "text": chunk["text"],
            }
            for chunk in relevant
        ]

    return search_knowledge_base


def build_tool_declaration(reformulate_tool, search_tool):
    """Tell Gemini which tools exist and what arguments they take (the descriptions are the tools' docstrings)."""
    return types.Tool(function_declarations=[
        types.FunctionDeclaration(
            name=reformulate_tool.__name__,
            description=inspect.cleandoc(reformulate_tool.__doc__),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "standalone_question": types.Schema(
                        type=types.Type.STRING,
                        description="The rewritten question that replaces all vague pronouns or references "
                                    "with the concrete nouns and facts established in the chat history.",
                    )
                },
                required=["standalone_question"],
            ),
        ),
        types.FunctionDeclaration(
            name=search_tool.__name__,
            description=inspect.cleandoc(search_tool.__doc__),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "standalone_query": types.Schema(
                        type=types.Type.STRING,
                        description="A complete, fully qualified search question with clear context.",
                    )
                },
                required=["standalone_query"],
            ),
        ),
    ])


def build_sources(store: KnowledgeStore, chunks):
    """Turn the retrieved chunk dicts into API citations (snippet, scores, screenshot URLs)."""
    sources = []
    for chunk in chunks:
        sources.append(RetrievedSource(
            document=chunk["document"],
            chunk_index=chunk["chunk_index"],
            snippet=snippet_of(chunk["text"]),
            distance=chunk["distance"],
            portal=chunk.get("portal", ""),
            title=chunk.get("title", ""),
            section=chunk.get("section", ""),
            bm25_score=chunk.get("bm25_score", 0.0),
            rrf_score=chunk.get("rrf_score", 0.0),
            retrieved_by=chunk.get("retrieved_by", []),
            images=resolve_image_urls(chunk.get("images", []), store.static_root),
        ))
    return sources


# ============================================================
# GENERATE ANSWER
# ============================================================
class LLMClient:


    def __init__(self):
        self.last_error = None
        load_dotenv()

        self.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set. Add it to the .env file.")
        self.model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
        # Thinking models count their internal "thinking" tokens inside this limit, so keep it generous.
        self.max_output_tokens = int(os.getenv("MAX_OUTPUT_TOKENS", "4096"))
        timeout_seconds = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))

        # Google GenAI SDK (replaces the OpenAI SDK + openai-agents). No GEMINI_ENDPOINT is needed any more:
        # the SDK talks to Gemini's own API directly. v1beta is pinned so behaviour is the same on every SDK version.
        self.client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(api_version="v1beta", timeout=int(timeout_seconds * 1000)),
        )

    async def _chat_with_tools(self, contents, config, tools):
        """
        The tool loop (this is what the openai-agents `Runner` did for us before):

            ask Gemini --> it asks for a tool --> we run the tool --> send the result back --> ask again
            ... until Gemini answers with plain text (or MAX_TOOL_ROUNDS is reached).

        Returns the last Gemini response and the total token usage.
        """
        usage = {"prompt": 0, "output": 0, "total": 0}
        response = None
        for round_number in range(MAX_TOOL_ROUNDS + 1):
            response = await self.client.aio.models.generate_content(
                model=self.model, contents=contents, config=config
            )
            meta = getattr(response, "usage_metadata", None)
            if meta is not None:
                usage["prompt"] += getattr(meta, "prompt_token_count", 0) or 0
                usage["output"] += getattr(meta, "candidates_token_count", 0) or 0
                usage["total"] += getattr(meta, "total_token_count", 0) or 0

            calls = response.function_calls or []
            if not calls or round_number == MAX_TOOL_ROUNDS:
                break

            # Keep the model's own turn exactly as returned (Gemini 3 needs its thought signatures back),
            # then answer every requested call in ONE user turn, in the same order.
            contents.append(response.candidates[0].content)
            result_parts = []
            for call in calls:
                tool = tools.get(call.name)
                if tool is None:
                    result = {"error": f"Unknown tool: {call.name}"}
                else:
                    try:
                        result = tool(**(call.args or {}))
                    except Exception:
                        logger.exception("Tool %s failed", call.name)
                        result = {"error": "The tool failed. Answer without it or say you do not know."}
                result_parts.append(types.Part.from_function_response(name=call.name, response={"result": result}))
            contents.append(types.Content(role="user", parts=result_parts))
        return response, usage

    async def generate_answer(self, store,history,question,portal=None):
        reformulate_tool = make_contextualize_tool()
        tracker = SearchTracker()  # filled by the search tool during the run
        search_tool = make_search_tool(store, portal, tracker)
        tools = {fn.__name__: fn for fn in (reformulate_tool, search_tool)}

        config = types.GenerateContentConfig(
            system_instruction=AGENT_INSTRUCTIONS,
            tools=[build_tool_declaration(reformulate_tool, search_tool)],
            max_output_tokens=self.max_output_tokens,
            # We run the tool loop ourselves (see _chat_with_tools), so the SDK must not do it as well.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        que_with_history=build_prompt(question,history)
        contents = [types.Content(role="user", parts=[types.Part.from_text(text=que_with_history)])]
        try:
            response, usage = await self._chat_with_tools(contents, config, tools)
        except errors.APIError as e:#communication problem with the Gemini API (network, quota, bad key/model...)
            self.last_error = e
            logger.error("Gemini API error (code=%s): %s", getattr(e, "code", None), e)
            return AskApiResponse(question=question, answer=UPSTREAM_ERROR_ANSWER, sources=[], mode="refusal")

        logger.info(
            "Gemini run completed. Input tokens: %s | Output tokens: %s | Total tokens: %s",
            usage["prompt"], usage["output"], usage["total"],
        )

        text = "" if response.function_calls else (response.text or "").strip()

        # The MODE is decided here, from what really happened, not from what the LLM claims:
        #   no search at all            -> "direct"  (greeting / small talk)
        #   searched, nothing relevant  -> "refusal"
        #   searched, chunks used       -> "rag" (citations come from those chunks)
        if not text:
            logger.warning("Gemini returned no text (finish/tool-round limit)")
            return AskApiResponse(question=question, answer=EMPTY_ANSWER, sources=[], mode="refusal")
        if text == REFUSAL_ANSWER:
            return AskApiResponse(question=question, answer=REFUSAL_ANSWER, sources=[], mode="refusal")
        if tracker.searches == 0:
            return AskApiResponse(question=question, answer=text, sources=[], mode="direct")
        if not tracker.chunks:
            # The search found nothing relevant, so an answer would be ungrounded. Do not let it through.
            return AskApiResponse(question=question, answer=REFUSAL_ANSWER, sources=[], mode="refusal")
        return AskApiResponse(
            question=question, answer=text, sources=build_sources(store, tracker.chunks), mode="rag"
        )

r'''

User question
      ↓
Create query embedding
      ↓
FAISS search()
      ↓
distances + positions
      ↓
Use positions to get the actual document chunks
      ↓
build_context(chunks)
      ↓
build_prompt(question, chunks)
      ↓
Send this prompt + context to LLM
      ↓
LLM generates final answer



NEXT SESSION:----

          conversation history
                  +
             new question
                  ↓
          understand/rewrite
             the question (LLM call)
                  ↓
             embed_text()
                  ↓
               FAISS
                  ↓
             retrieved chunks
                  ↓
            build_prompt()
                  ↑
          conversation history
                  ↓
              LLMClient
                  ↓
          context-aware answer
                  ↓
        save question + answer
          into conversation

          
# ============================================================
# AGENTIC RAG WITH FAISS AS A TOOL
# ============================================================
#
# Normal RAG:
# User Question
#      ↓
# Python calls FAISS
#      ↓
# Retrieve relevant chunks
#      ↓
# Build prompt
#      ↓
# LLM generates answer
#
# Agentic RAG:
# User Question + Conversation History
#      ↓
# Agent
#      ↓
# Agent resolves follow-up questions
#      ↓
# Agent creates a standalone query
#      ↓
# FAISS search tool
#      ↓
# Relevant chunks (context injected to the agent)
#      ↓
# Agent generates final answer
#
# IMPORTANT:
# FAISS itself does NOT understand conversation history.
# FAISS only performs vector similarity search.
#
# The Agent/LLM must convert an ambiguous question such as:
#
#     "Can I do it every day?"
#
# into a standalone query such as:
#
#     "Can employees work remotely every day?"
#
# before sending it to FAISS.


# ============================================================
# 1. FAISS SEARCH FUNCTION
# ============================================================

def search_knowledge_base(query: str, top_k: int = 3):
    """
    Search the company knowledge base.

    The query must be standalone and self-contained.
    The function converts the query into an embedding,
    searches FAISS, and returns relevant chunks.
    """

    # Convert the standalone query into an embedding
    query_vector = embed_text(query)

    # Search FAISS for the most similar chunks
    distances, positions = vector_index.search(query_vector, top_k)

    results = []

    for distance, position in zip(distances, positions):

        # Ignore results that are too far away
        if distance > REFUSAL_DISTANCE:
            continue

        results.append({
            "text": chunks[position]["text"],
            "document": chunks[position]["document"],
            "distance": float(distance)
        })

    return results


# ============================================================
# 2. EXPOSE FAISS SEARCH AS AN AGENT TOOL
# ============================================================

@function_tool
def search_knowledge_base_tool(query: str):
    """
    Search the company knowledge base.

    IMPORTANT:
    The query must be a standalone, self-contained question.

    Example:

    Bad query:
        "Can I do it every day?"

    Good query:
        "Can employees work remotely every day?"
    """

    return search_knowledge_base(query)


# ============================================================
# 3. AGENT INSTRUCTIONS
# ============================================================

AGENT_INSTRUCTIONS = """
You are an AI assistant for the company's knowledge base.

Use the search_knowledge_base_tool whenever company
knowledge is required.

The search tool accepts ONLY standalone queries.

If the user's question depends on previous conversation,
use the conversation history to understand what they mean
and rewrite the question into a standalone query BEFORE
calling the search tool.

For example:

Previous conversation:
User: What is the remote work policy?
Assistant: Employees can work remotely three days per week.

New question:
Can I do it every day?

Rewrite it as:
Can employees work remotely every day?

Then send the rewritten question to the search tool.

Never send an ambiguous query such as:
"Can I do it every day?"

After retrieving the knowledge-base context, answer the
user using only the retrieved context.

If the answer cannot be found in the knowledge base,
reply exactly:

I do not know based on the current knowledge base.
"""


# ============================================================
# 4. CREATE THE AGENT
# ============================================================

agent = Agent(
    name="Knowledge Assistant",
    instructions=AGENT_INSTRUCTIONS,
    tools=[search_knowledge_base_tool],
    model=MODEL
)


# ============================================================
# 5. RUN THE AGENT WITH CONVERSATION HISTORY
# ============================================================

conversation_history = [
    {
        "role": "user",
        "content": "What is the remote work policy?"
    },
    {
        "role": "assistant",
        "content": "Employees can work remotely three days per week."
    }
]

new_question = "Can I do it every day?"


# The Agent receives both the conversation history
# and the new question.
#
# The Agent understands that "it" means "working remotely"
# and creates a standalone query before using FAISS.

input_text = f"""
Conversation history:
{conversation_history}

New user question:
{new_question}
"""


result = await Runner.run(
    agent,
    input=input_text
)

answer = result.final_output


# ============================================================
# FINAL FLOW
# ============================================================
#
# User:
# "Can I do it every day?"
#
#             ↓
#
# Conversation History
#
#             ↓
#
# Agent understands "it"
#
#             ↓
#
# Standalone query:
# "Can employees work remotely every day?"
#
#             ↓
#
# search_knowledge_base_tool()
#
#             ↓
#
# embed_text(query)
#
#             ↓
#
# FAISS
#
#             ↓
#
# Relevant chunks
#
#             ↓
#
# Distance filtering
#
#             ↓
#
# Agent
#
#             ↓
#
# Final answer
#
#
# IMPORTANT ARCHITECTURE CHANGE:
#
# We do NOT remove FAISS or store.search().
#
# FAISS is still responsible for vector retrieval.
#
# The difference is that the Agent now controls:
#
#   1. Whether knowledge-base search is needed
#   2. What query should be searched
#   3. How conversation history should be used
#
# Therefore:
#
# Normal RAG:
# Python controls retrieval.
#
# Agentic RAG:
# Agent controls retrieval through a tool.
#
# FAISS remains the retrieval engine.
```
=============================================================
                 User question
                       ↓
                     Agent
                       ↓
             ┌─────────┴─────────┐
             ↓                   ↓
       Standalone            Ambiguous
             ↓                   ↓
        use as-is          rewrite using
                            conversation
             ↓                   ↓
             └─────────┬─────────┘
                       ↓
       search_knowledge_base_tool()
                       ↓
                     FAISS
                       ↓
                 Retrieved chunks
                       ↓
                     Agent
                       ↓
                  Final answer
=============================================================
User:
"Can I do it every day?"
        ↓
      Agent
        ↓
Agent understands conversation history
        ↓
Agent creates a good standalone query
        ↓
search_knowledge_base_tool(
    "Can employees work remotely every day?"
)
        ↓
      FAISS
'''