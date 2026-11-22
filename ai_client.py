import os
from dotenv import load_dotenv
from openai import AsyncOpenAI,OpenAIError
from agents import (
    Agent,
    Runner,
    set_default_openai_api, 
    set_default_openai_client,
    ModelSettings,function_tool
)
from agents.exceptions import ModelBehaviorError
from models import AskResponse,AskApiResponse,RetrievedSource
from store import KnowledgeStore
from mdx_loader import resolve_image_urls
from logger_config import get_logger

logger=get_logger(__name__)

 
def snippet_of(text, limit=12): 
    words = text.split() 
    if len(words) <= limit: 
        return " ".join(words) 
    return " ".join(words[:limit]) + " ..." 
 


AGENT_INSTRUCTIONS = """
You are a documentation assistant for the product's Admin, Client and Public portals. You must return an AskResponse object.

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
- If context is missing, insufficient, or no chunks match, set answer exactly to: "I do not know based on the current knowledge base."

3. FIELD POPULATION:
- question: The user's input question.
- answer: The final formulated response.
- sources: ALWAYS return []. The server attaches the exact citations itself.
- mode: "rag" (when context chunks are used), "direct" (for small talk/greetings), or "refusal" (when knowledge is not found).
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
# GENERATE ANSWER
# ============================================================
r'''
A function tool can take inputs—in fact, it takes query: str and top_k: int = 3 directly from the LLM.

We used make_search_tool because the LLM should only provide query arguments, not internal application dependencies like store.
'''
def make_contextualize_tool():
    @function_tool
    def reformulate_question_from_history(standalone_question: str) -> str:
        """
        Use this tool ONLY when the user's latest question depends on previous conversation history.

        DO NOT USE this tool if:
        - The question is already clear, complete, and self-contained (e.g., "What is the annual leave policy?").
        - The answer can be found directly from the current context without needing clarification.

        USE THIS TOOL ONLY WHEN:
        - The user asks an ambiguous follow-up referencing prior conversation (e.g., using pronouns
          like "it", "they", "that policy", or relative phrases like "what about the second option?").

        Args:
            standalone_question: The rewritten question that replaces all vague pronouns or references
                                 with the concrete nouns and facts established in the chat history.
        """
        logger.info("Reformulated question: %s", standalone_question)
        # Returns the resolved standalone question back to the agent
        return standalone_question

    return reformulate_question_from_history



def make_search_tool(store: KnowledgeStore, portal, sink):
    """
    Builds the search tool for ONE request.

    store  : the KnowledgeStore (hidden from the LLM, which only sees the arguments below)
    portal : optional portal filter from the API request (admin / client / public). The LLM cannot change it.
    sink   : a list this tool appends the chunks it really returned to. After the agent finishes, those
             chunks become the citations, so sources can never be invented or mis-copied by the LLM.
    """
    @function_tool
    def search_knowledge_base(standalone_query: str, top_k: int = 4):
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

        Args:
            standalone_query: A complete, fully qualified search question with clear context.
            top_k: Number of chunks to retrieve (default: 4, max: 8).
        """
        top_k = max(1, min(int(top_k), 8))
        retrieved = store.search(standalone_query, k=top_k, portal=portal)
        relevant = store.filter_relevant(retrieved)
        logger.info("Retrieved %d chunks, %d passed the relevance gate", len(retrieved), len(relevant))

        if not relevant:
            return {"answer": REFUSAL_ANSWER, "sources": []}

        known = {(c["document"], c["chunk_index"]) for c in sink}
        for chunk in relevant:
            if (chunk["document"], chunk["chunk_index"]) not in known:
                sink.append(chunk)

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


class LLMClient:


    def __init__(self):
        self.last_error = None
        load_dotenv()
        os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "true"

        self.api_key = os.getenv("GEMINI_API_KEY")
        self.base_url = os.getenv("GEMINI_ENDPOINT")
        self.model = os.getenv("GEMINI_MODEL")

        set_default_openai_api("chat_completions")

        self.gemini_client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=30,
        )
        set_default_openai_client(self.gemini_client, use_for_tracing=False)

    async def generate_answer(self, store,history,question,portal=None):
        reformulate_tool = make_contextualize_tool()
        retrieved_chunks = []  # filled by the search tool during the run
        search_tool = make_search_tool(store, portal, retrieved_chunks)
        agent = Agent(
            name="knowledge_agent",
            instructions=AGENT_INSTRUCTIONS,
            model=self.model,
            model_settings=ModelSettings(max_tokens=1500),
            output_type=AskResponse,
            tools=[reformulate_tool,search_tool]
        )
        que_with_history=build_prompt(question,history)
        try:
            response = await Runner.run(
                agent,
                input=que_with_history
            )
            logger.info("response was :"+str(response.raw_responses))
            logger.info("response was :"+str(response.to_input_list()))
            # In short: raw_responses is an outbox log of what the
            #  model produced, while to_input_list() is the full
            #  chat transcript representing the state of the
            #  conversation.

            #in to_input_list-> The agent framework converted your
            # Python list into a string and tagged it as 'type':
            # 'function_call_output'.
            usage = response.context_wrapper.usage
            logger.info(
    "Agent run completed. Input tokens: %s | Output tokens: %s | Total tokens: %s",
    usage.input_tokens,
    usage.output_tokens,
    usage.total_tokens,
)

            result = response.final_output
            mode = result.mode
            if mode == "rag" and not retrieved_chunks:
                # The model claims it used the documents but the search returned nothing relevant.
                # Do not let an ungrounded answer through.
                logger.warning("mode=rag without retrieved chunks; converting to refusal")
                return AskApiResponse(question=question, answer=REFUSAL_ANSWER, sources=[], mode="refusal")
            # Citations come from what the tool really returned, not from what the LLM wrote.
            sources = build_sources(store, retrieved_chunks) if mode == "rag" else []
            return AskApiResponse(question=question, answer=result.answer, sources=sources, mode=mode)
        except ModelBehaviorError as e:#not proper response format
                logger.error("LLM failed structured JSON output constraint: %s", e)
                return AskApiResponse(
                    question=question,
                    answer="I encountered a problem formatting the response. Please rephrase your query.",
                    sources=[],
                    mode="refusal",
                )
        except OpenAIError as e:#communication problem with llm service
                logger.error("OpenAI/Gemini upstream API communication error: %s", e)
                return AskApiResponse(
                    question=question,
                    answer="Upstream knowledge service is temporarily unavailable. Please try again shortly.",
                    sources=[],
                    mode="refusal",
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