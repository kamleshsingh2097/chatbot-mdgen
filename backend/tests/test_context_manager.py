"""
Tests for the token budget + rolling summary logic (no network, no LLM calls).
Run from the project root:   python -m unittest discover -s tests -v
"""

import asyncio
import tempfile
import unittest
from pathlib import Path

from app.config import settings
from app.chat.context import (
    ConversationSummarizer,
    MessageTooLong,
    TokenCounter,
    build_context,
    cap_message,
    check_input_size,
    ensure_messages,
    format_state,
    messages_from_turns,
    new_message,
    per_message_cap,
    plan_summarization,
    select_recent,
    update_state,
)
from app.chat.sessions import SessionStore


class FakeLLM:
    """Stands in for Gemini: 1 token per word, and a deterministic 'summary' that keeps exact values."""

    def __init__(self):
        self.summaries = 0

    async def count_tokens(self, text):
        return len(text.split())

    async def summarize(self, existing_summary, messages_text, max_words, portal_id=""):
        self.summaries += 1
        words = (existing_summary + " " + messages_text).split()
        # keep exact values (ids/dates/amounts) first, then trim to the limit
        exact = [w for w in words if any(c.isdigit() for c in w)]
        rest = [w for w in words if w not in exact]
        return " ".join((exact + rest)[:max_words])


def msg(i, role, tokens, text=None):
    return new_message(i, role, text or ("word " * tokens).strip(), tokens, "")


class SelectionTests(unittest.TestCase):
    def test_newest_first_within_budget_then_chronological(self):
        messages = [msg(i, "user" if i % 2 else "assistant", 100) for i in range(1, 21)]  # 2,000 tokens
        recent, used = select_recent(messages, 0, history_budget=500, min_recent=4, cap=1000)
        self.assertEqual([m["id"] for m in recent], [16, 17, 18, 19, 20])  # newest 5, in order
        self.assertEqual(used, 500)

    def test_min_recent_messages_always_kept(self):
        messages = [msg(i, "user", 900) for i in range(1, 7)]
        recent, _ = select_recent(messages, 0, history_budget=500, min_recent=4, cap=1000)
        self.assertEqual([m["id"] for m in recent], [3, 4, 5, 6])

    def test_summarized_messages_are_not_resent(self):
        messages = [msg(i, "user", 10) for i in range(1, 11)]
        recent, _ = select_recent(messages, 8, history_budget=1000, min_recent=4, cap=1000)
        self.assertEqual([m["id"] for m in recent], [9, 10])

    def test_oversized_single_message_is_truncated(self):
        big = msg(1, "assistant", 5000)
        capped = cap_message(big, per_message_cap())
        self.assertLessEqual(capped["token_count"], per_message_cap())
        self.assertTrue(capped["content"].endswith("[truncated]"))
        self.assertEqual(big["token_count"], 5000)  # the stored original is untouched

    def test_long_input_is_rejected(self):
        with self.assertRaises(MessageTooLong):
            check_input_size(settings.MAX_INPUT_TOKENS + 1)
        check_input_size(settings.MAX_INPUT_TOKENS)  # exactly at the limit is fine


class SummarizationPlanTests(unittest.TestCase):
    def test_no_summary_until_history_exceeds_budget(self):
        messages = [msg(i, "user", 100) for i in range(1, 11)]  # 1,000 tokens
        self.assertEqual(plan_summarization(messages, 0, 4000, 4, 2000), [])

    def test_only_oldest_messages_are_folded_and_recent_stay_verbatim(self):
        messages = [msg(i, "user", 100) for i in range(1, 61)]  # 6,000 tokens > 4,000
        fold = plan_summarization(messages, 0, 4000, 4, 2000)
        recent, _ = select_recent(messages, 0, 4000, 4, 2000)
        self.assertEqual(fold[0]["id"], 1)
        self.assertEqual(fold[-1]["id"], recent[0]["id"] - 1)  # no gap, no overlap
        self.assertGreaterEqual(len(recent), 4)


class StateTests(unittest.TestCase):
    def test_exact_values_are_captured_verbatim(self):
        state = update_state(None, "My name is priya. Order ORD-48213 on 2026-03-14 cost $1,250.50, NAICS 541511")
        self.assertEqual(state["name"], "Priya")
        self.assertIn("ORD-48213", state["identifiers"])
        self.assertIn("NAICS 541511", state["identifiers"])
        self.assertIn("2026-03-14", state["dates"])
        self.assertIn("$1,250.50", state["amounts"])
        self.assertIn("ORD-48213", format_state(state))

    def test_state_accumulates_and_is_capped(self):
        state = None
        for n in range(30):
            state = update_state(state, f"ticket TCK-{1000 + n}")
        self.assertEqual(len(state["identifiers"]), 10)
        self.assertIn("TCK-1029", state["identifiers"])  # newest kept


class LongConversationSimulation(unittest.TestCase):
    """100+ messages with the real SessionStore: the prompt always stays under budget and early details survive."""

    def test_100_plus_messages(self):
        llm = FakeLLM()
        counter = TokenCounter(llm)
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            summarizer = ConversationSummarizer(store, llm, counter)
            sid = "sess_simulation_1"
            limit = settings.MODEL_CONTEXT_WINDOW - settings.RESERVED_FOR_OUTPUT
            last_upto = 0

            async def run():
                nonlocal last_upto
                for turn in range(1, 61):  # 60 turns = 120 messages
                    if turn == 1:
                        q = "My name is Asha and my order ORD-48213 from 2026-03-14 for $1,250.50 failed"
                    elif turn <= 30:
                        q = f"question {turn} about pricing " + "detail " * 90   # topic A
                    else:
                        q = f"question {turn} about notifications " + "detail " * 90  # topic B (topic change)
                    answer = "answer " * 120

                    session = store.get("client", sid)
                    state = update_state((session or {}).get("state"), q)
                    ctx = build_context(
                        messages=ensure_messages(session),
                        summarized_up_to=int((session or {}).get("summarized_up_to", 0)),
                        summary=(session or {}).get("summary", ""),
                        summary_tokens=int((session or {}).get("summary_tokens", 0)),
                        state=state,
                        system_tokens=800,
                        question_tokens=await counter.count(q),
                    )
                    self.assertLessEqual(ctx.total_estimate, limit, f"turn {turn} over budget")
                    self.assertLessEqual(ctx.history_tokens, settings.HISTORY_BUDGET + 3 * per_message_cap())
                    self.assertEqual(ctx.trimmed_messages, 0)

                    saved = store.append_turn(
                        "client", sid, {"question": q, "answer": answer, "mode": "rag", "usage": {}},
                        user_tokens=await counter.count(q), assistant_tokens=await counter.count(answer), state=state,
                    )
                    await summarizer.summarize_once("client", sid)  # in production this runs in the background

                    upto = store.get("client", sid)["summarized_up_to"]
                    self.assertGreaterEqual(upto, last_upto)  # only ever moves forward
                    last_upto = upto

            asyncio.run(run())

            final = store.get("client", sid)
            self.assertEqual(len(final["messages"]), 120)          # nothing is ever deleted
            self.assertGreater(final["summarized_up_to"], 0)        # older messages were folded
            self.assertLessEqual(final["summary_tokens"], settings.SUMMARY_MAX_TOKENS)
            self.assertIn("ORD-48213", final["state"]["identifiers"])  # early exact value still known
            self.assertIn("ORD-48213", format_state(final["state"]))
            self.assertEqual(final["state"]["name"], "Asha")
            self.assertGreater(llm.summaries, 1)

            # topic change: the newest messages (topic B) are verbatim in the next prompt
            ctx = build_context(
                messages=ensure_messages(final), summarized_up_to=final["summarized_up_to"],
                summary=final["summary"], summary_tokens=final["summary_tokens"], state=final["state"],
                system_tokens=800, question_tokens=50,
            )
            self.assertIn("notifications", ctx.history[-2]["content"])
            self.assertGreaterEqual(len(ctx.history), settings.MIN_RECENT_MESSAGES)

    def test_old_sessions_without_messages_are_migrated(self):
        turns = [{"question": "q1", "answer": "a1", "timestamp": "t"}, {"question": "q2", "answer": "a2"}]
        messages = messages_from_turns(turns)
        self.assertEqual([m["id"] for m in messages], [1, 2, 3, 4])
        self.assertTrue(all(m.get("estimated") for m in messages))
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            store.append_turn("client", "sess_old_one", {"question": "q1", "answer": "a1"}, 5, 5)
            raw = store._read()
            raw["client"]["sess_old_one"].pop("messages")  # simulate an old file
            store._write(raw)
            saved = store.append_turn("client", "sess_old_one", {"question": "q2", "answer": "a2"}, 5, 5)
            self.assertEqual([m["id"] for m in saved["messages"]], [1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
