"""
Tests for "show only the chunks the answer used".
Run from backend/:   python -m unittest discover -s tests -v
"""

import unittest

from app.chat.utils import extract_used_source_ids, fallback_source_chunks, select_source_chunks
from app.llm.client import SearchTracker, make_search_tool


def chunk(source_id, score):
    return {"source_id": source_id, "rrf_score": score}


class MarkerParsingTests(unittest.TestCase):
    def test_marker_is_removed_and_ids_returned(self):
        text, ids = extract_used_source_ids("Open Settings.\n\n[[sources: S1, S3]]")
        self.assertEqual(text, "Open Settings.")
        self.assertEqual(ids, ["S1", "S3"])

    def test_case_and_position_do_not_matter(self):
        text, ids = extract_used_source_ids("Step one.\n[[Sources: s2]]\nStep two.")
        self.assertEqual(ids, ["S2"])
        self.assertNotIn("sources", text.lower())

    def test_none_means_no_chunk_was_used(self):
        text, ids = extract_used_source_ids("I do not know based on the current portal's documentation.\n[[sources: none]]")
        self.assertEqual(ids, [])
        self.assertEqual(text, "I do not know based on the current portal's documentation.")

    def test_missing_marker(self):
        text, ids = extract_used_source_ids("No marker here")
        self.assertEqual(text, "No marker here")
        self.assertIsNone(ids)

    def test_duplicates_and_junk_ignored(self):
        _, ids = extract_used_source_ids("x [[sources: S2, junk, S2, S10]]")
        self.assertEqual(ids, ["S2", "S10"])


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [chunk("S1", 0.032), chunk("S2", 0.030), chunk("S3", 0.012), chunk("S4", 0.011)]

    def ids(self, chunks):
        return [c["source_id"] for c in chunks]

    def test_only_the_chunks_the_model_named_are_shown(self):
        chosen, how = select_source_chunks(self.chunks, ["S2"])
        self.assertEqual((self.ids(chosen), how), (["S2"], "model"))

    def test_model_order_is_kept(self):
        chosen, _ = select_source_chunks(self.chunks, ["S3", "S1"])
        self.assertEqual(self.ids(chosen), ["S3", "S1"])

    def test_none_gives_no_sources(self):
        self.assertEqual(select_source_chunks(self.chunks, []), ([], "none"))

    def test_unknown_ids_fall_back_to_close_scores(self):
        chosen, how = select_source_chunks(self.chunks, ["S9"])
        self.assertEqual((self.ids(chosen), how), (["S1", "S2"], "fallback"))

    def test_no_marker_falls_back_to_close_scores_not_everything(self):
        chosen, how = select_source_chunks(self.chunks, None)
        self.assertEqual((self.ids(chosen), how), (["S1", "S2"], "fallback"))

    def test_fallback_without_scores_is_capped(self):
        chunks = [{"source_id": f"S{i}"} for i in range(1, 7)]
        self.assertEqual(len(fallback_source_chunks(chunks)), 3)


class FakeRetriever:
    def __init__(self, results_per_call):
        self.results_per_call = list(results_per_call)

    def search(self, query, k=4):
        return self.results_per_call.pop(0)

    def filter_relevant(self, results):
        return results


def doc_chunk(doc, index, text):
    return {"document": doc, "chunk_index": index, "title": doc, "section": "Sec", "text": text, "rrf_score": 0.03}


class ToolIdTests(unittest.TestCase):
    def test_chunks_get_stable_ids_across_searches(self):
        a, b, c = doc_chunk("a.mdx", 0, "A"), doc_chunk("b.mdx", 0, "B"), doc_chunk("c.mdx", 0, "C")
        tracker = SearchTracker()
        search = make_search_tool(FakeRetriever([[a, b], [b, c]]), tracker)

        first = search("first")
        second = search("second")

        self.assertEqual([r["id"] for r in first], ["S1", "S2"])
        self.assertEqual([r["id"] for r in second], ["S2", "S3"])  # chunk b keeps its id
        self.assertEqual([x["source_id"] for x in tracker.chunks], ["S1", "S2", "S3"])
        self.assertNotIn("rrf_score", first[0])  # scores are not shown to the model


if __name__ == "__main__":
    unittest.main()
