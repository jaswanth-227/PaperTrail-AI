"""python -m unittest evaluation.test_auto_eval  (no API calls)"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

from evaluation import auto_eval as a

TEXT = "A fact about segmentation of images. " * 20


def chunk(paper, index):
    return {"paper_id": paper, "title": paper, "page_number": 1,
            "chunk_index": index, "text": TEXT}


def reply(text):
    return NS(choices=[NS(message=NS(content=text))])


class AutoEval(unittest.TestCase):

    def test_references_and_short_text_skipped(self):
        refs = {"text": "Smith 2019 doi arXiv [1] [2] [3] [4] [5] " * 20}
        self.assertFalse(a.usable(refs))
        self.assertFalse(a.usable({"text": "short"}))
        self.assertTrue(a.usable(chunk("p", 0)))

    def test_vague_questions_rejected(self):
        for text in ("What does this paper do?", "SKIP"):
            with mock.patch.object(a, "generate_with_retry",
                                   return_value=reply(text)):
                self.assertEqual(a.write_question(chunk("p", 0)), "")

    def test_full_run_scores_and_reuses_questions(self):
        chunks = [chunk("x", 0), chunk("y", 0)]
        with tempfile.TemporaryDirectory() as folder, \
             mock.patch.object(a, "QUESTIONS", Path(folder) / "q.json"), \
             mock.patch.object(a, "RESULTS", Path(folder) / "r.csv"), \
             mock.patch.object(a, "load_chunks", return_value=chunks), \
             mock.patch.object(a, "generate_with_retry",
                               return_value=reply("What is segmentation?")) as ask, \
             mock.patch.object(a, "search_with_reranking", return_value=chunks), \
             mock.patch.object(a.time, "sleep"):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                a.main(["--per-paper", "1"])
                a.main([])
        self.assertEqual(ask.call_count, 2)
        self.assertIn("hit@1 %: 50.0", out.getvalue())
        self.assertIn("hit@6 %: 100.0", out.getvalue())
        self.assertIn("MRR: 0.75", out.getvalue())

    def test_answers_and_spread(self):
        cases = [{"paper_id": p} for p in "aaabbb"]
        self.assertEqual(a.spread(cases, 2), {0, 3})
        case = {**chunk("x", 0), "question": "q?"}
        with mock.patch.object(a, "search_with_reranking",
                               return_value=[chunk("x", 0)]), \
             mock.patch.object(a, "assess_relevance",
                               return_value={"verdict": "SUFFICIENT"}), \
             mock.patch.object(a, "generate_answer", return_value={
                 "answer": "a", "retrieved_chunks": []}), \
             mock.patch.object(a, "evaluate_faithfulness", return_value={
                 "faithfulness_score": 100.0, "status": "EVALUATED"}):
            row = a.run_case(case, True)
        self.assertEqual((row["rank"], row["faithfulness"]), (1, 100.0))


if __name__ == "__main__":
    unittest.main()
