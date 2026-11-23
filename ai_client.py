"""
Swappable LLM client behind BaseLLMClient.
- Phase 1: GeminiLLMClient (google-genai SDK, gemini-3.5-flash-lite)
- Phase 2: OpenAICompatLLMClient (openai SDK, openai/gpt-oss-120b)
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors, types

from config import settings
from interfaces import BaseLLMClient, BaseRetriever
from logger_config import get_logger, log_token_usage
from mdx_loader import resolve_image_urls
from models import ChatResponse, RetrievedSource, TokenUsage

logger = get_logger(__name__)

MAX_TOOL_ROUNDS = 4
REFUSAL_ANSWER = "I do not know based on the current portal's documentation."
EMPTY_ANSWER = "I could not generate an answer right now. Please try again."
UPSTREAM_ERROR_ANSWER = "The documentation assistant is temporarily unavailable. Please try again shortly."


def snippet_of(text: str, limit: int = 16) -> str:
    words = text.split()
    if len(words) <= limit:
        return " ".join(words)
    return " ".join(words[:limit]) + " ..."


def build_portal_instructions(portal_id: str) -> str:
    return f"""
You are the dedicated documentation assistant for the **{portal_id.upper()}** portal ONLY.

1. ROUTING:
- Respond to simple greetings and small talk directly without calling tools.
- If the user's question relies on prior chat history (e.g., "it", "they", "that screen"), first call `reformulate_question_from_history`, then call `search_knowledge_base`.
- If the question is already standalone, call `search_knowledge_base` directly.
- Preserve exact technical terms (API paths, button labels, field names, error codes) in your search query.

2. STRICT ISOLATION & GROUNDING RULES:
- Answer using ONLY the retrieved chunks from the {portal_id.upper()} portal.
- NEVER guess, fabricate URLs, or reference features from other portals.
- For how-to questions, give a clear numbered list using exact button and field names from the chunks.
- If context is missing, insufficient, or no chunks match, reply EXACTLY: "{REFUSAL_ANSWER}"

3. OUTPUT:
- Reply with clean Markdown text only. Do not output JSON.
- Do not write a manual list of sources; the server attaches clickable citations automatically.
""".strip()


def build_prompt(question: str, history: list[dict[str, str]]) -> str:
    if not history:
        history_text = "No prior conversation history."
    else:
        lines = [
            f"{'User' if t.get('role') == 'user' else 'Assistant'}: {t.get('content', '').strip()}"
            for t in history
        ]
        history_text = "\n".join(lines)

    return (
        f"Conversation History:\n```\n{history_text}\n```\n\n"
        f"Current Question:\n```\n{question}\n```\n\nAnswer:"
    )


class SearchTracker:
    def __init__(self) -> None:
        self.searches = 0
        self.chunks: list[dict[str, Any]] = []


def make_contextualize_tool():
    def reformulate_question_from_history(standalone_question: str) -> str:
        """
        Rewrite an ambiguous follow-up question into a standalone search question
        using the conversation history.
        """
        logger.info("Reformulated question: %s", standalone_question)
        return standalone_question

    return reformulate_question_from_history


def make_search_tool(retriever: BaseRetriever, tracker: SearchTracker):
    def search_knowledge_base(standalone_query: str):
        """
        Search this portal's documentation using hybrid FAISS + BM25 retrieval.
        Pass a complete, standalone query.
        """
        tracker.searches += 1
        retrieved = retriever.search(standalone_query, k=settings.TOP_K)
        relevant = retriever.filter_relevant(retrieved)
        logger.info("Retrieved %d chunks, %d passed relevance gate", len(retrieved), len(relevant))

        if not relevant:
            return {"answer": REFUSAL_ANSWER, "sources": []}

        seen_keys = {(c["document"], c["chunk_index"]) for c in tracker.chunks}
        for chunk in relevant:
            key = (chunk["document"], chunk["chunk_index"])
            if key not in seen_keys:
                tracker.chunks.append(chunk)
                seen_keys.add(key)

        return [
            {
                "title": chunk.get("title", chunk["document"]),
                "section": chunk.get("section", ""),
                "text": chunk["text"],
            }
            for chunk in relevant
        ]

    return search_knowledge_base


def build_sources(chunks: list[dict[str, Any]], static_root: Path | None) -> list[RetrievedSource]:
    return [
        RetrievedSource(
            document=chunk["document"],
            chunk_index=chunk["chunk_index"],
            portal=chunk.get("portal", ""),
            title=chunk.get("title", ""),
            section=chunk.get("section", ""),
            url=chunk.get("url", ""),
            snippet=snippet_of(chunk["text"]),
            distance=chunk.get("distance", 0.0),
            bm25_score=chunk.get("bm25_score", 0.0),
            rrf_score=chunk.get("rrf_score", 0.0),
            retrieved_by=chunk.get("retrieved_by", []),
            images=resolve_image_urls(chunk.get("images", []), static_root),
        )
        for chunk in chunks
    ]


class GeminiLLMClient(BaseLLMClient):
    """Phase 1 LLM client powered by Google GenAI SDK."""

    def __init__(self) -> None:
        if not settings.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set in .env.")
        self.model = settings.GEMINI_MODEL
        self.max_output_tokens = settings.MAX_OUTPUT_TOKENS
        self.client = genai.Client(
            api_key=settings.GEMINI_API_KEY,
            http_options=types.HttpOptions(
                api_version="v1beta",
                timeout=int(settings.LLM_TIMEOUT_SECONDS * 1000),
            ),
        )

    def _build_tool_declaration(self, reformulate_tool, search_tool) -> types.Tool:
        return types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name=reformulate_tool.__name__,
                    description=inspect.cleandoc(reformulate_tool.__doc__ or ""),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "standalone_question": types.Schema(
                                type=types.Type.STRING,
                                description="Rewritten self-contained question.",
                            )
                        },
                        required=["standalone_question"],
                    ),
                ),
                types.FunctionDeclaration(
                    name=search_tool.__name__,
                    description=inspect.cleandoc(search_tool.__doc__ or ""),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "standalone_query": types.Schema(
                                type=types.Type.STRING,
                                description="Complete, standalone documentation search query.",
                            )
                        },
                        required=["standalone_query"],
                    ),
                ),
            ]
        )

    async def _chat_with_tools(self, contents, config, tools):
        usage = TokenUsage()
        response = None

        for round_num in range(MAX_TOOL_ROUNDS + 1):
            response = await self.client.aio.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )
            meta = getattr(response, "usage_metadata", None)
            if meta is not None:
                usage.prompt_tokens += getattr(meta, "prompt_token_count", 0) or 0
                usage.completion_tokens += getattr(meta, "candidates_token_count", 0) or 0
                usage.total_tokens += getattr(meta, "total_token_count", 0) or 0

            calls = response.function_calls or []
            if not calls or round_num == MAX_TOOL_ROUNDS:
                break

            contents.append(response.candidates[0].content)
            result_parts = []
            for call in calls:
                fn = tools.get(call.name)
                if fn is None:
                    tool_output = {"error": f"Unknown tool: {call.name}"}
                else:
                    try:
                        tool_output = fn(**(call.args or {}))
                    except Exception:
                        logger.exception("Tool %s failed", call.name)
                        tool_output = {"error": "Tool execution failed."}
                result_parts.append(
                    types.Part.from_function_response(
                        name=call.name,
                        response={"result": tool_output},
                    )
                )
            contents.append(types.Content(role="user", parts=result_parts))

        return response, usage

    async def generate_answer(
        self,
        retriever: BaseRetriever,
        portal_id: str,
        history: list[dict[str, str]],
        question: str,
        static_root: Path | None = None,
    ) -> ChatResponse:
        reformulate_tool = make_contextualize_tool()
        tracker = SearchTracker()
        search_tool = make_search_tool(retriever, tracker)
        tools = {fn.__name__: fn for fn in (reformulate_tool, search_tool)}

        config = types.GenerateContentConfig(
            system_instruction=build_portal_instructions(portal_id),
            tools=[self._build_tool_declaration(reformulate_tool, search_tool)],
            max_output_tokens=self.max_output_tokens,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

        prompt = build_prompt(question, history)
        contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]

        try:
            response, usage = await self._chat_with_tools(contents, config, tools)
        except errors.APIError as exc:
            logger.error("Gemini API error (code=%s): %s", getattr(exc, "code", None), exc)
            return ChatResponse(
                question=question,
                answer=UPSTREAM_ERROR_ANSWER,
                portal_id=portal_id,
                sources=[],
                mode="refusal",
                usage=TokenUsage(),
            )

        text = "" if (response and response.function_calls) else (getattr(response, "text", "") or "").strip()

        if not text:
            mode, answer, sources = "refusal", EMPTY_ANSWER, []
        elif text == REFUSAL_ANSWER:
            mode, answer, sources = "refusal", REFUSAL_ANSWER, []
        elif tracker.searches == 0:
            mode, answer, sources = "direct", text, []
        elif not tracker.chunks:
            mode, answer, sources = "refusal", REFUSAL_ANSWER, []
        else:
            mode, answer, sources = "rag", text, build_sources(tracker.chunks, static_root)

        log_token_usage(
            logger=logger,
            portal_id=portal_id,
            provider="gemini",
            model=self.model,
            mode=mode,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
        )

        return ChatResponse(
            question=question,
            answer=answer,
            portal_id=portal_id,
            sources=sources,
            mode=mode,
            usage=usage,
        )


class OpenAICompatLLMClient(BaseLLMClient):
    """Phase 2 placeholder for openai/gpt-oss-120b (inactive in Phase 1)."""

    def __init__(self) -> None:
        raise NotImplementedError(
            "OpenAICompatLLMClient is reserved for Phase 2. Set LLM_PROVIDER=gemini in .env for Phase 1."
        )

    async def generate_answer(self, retriever, portal_id, history, question, static_root=None):
        raise NotImplementedError


def create_llm_client() -> BaseLLMClient:
    if settings.LLM_PROVIDER == "gemini":
        return GeminiLLMClient()
    if settings.LLM_PROVIDER == "openai_compat":
        return OpenAICompatLLMClient()
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.LLM_PROVIDER}")