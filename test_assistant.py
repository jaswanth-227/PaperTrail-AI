"""python -m unittest test_assistant

All web APIs are simulated, and Qdrant uses a temporary folder.
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import requests

import assistant
from research.paper_export import to_bibtex, to_csv
from research import auto_ingest, openalex, pdf_downloader, semantic_scholar
from retrieval import bm25_retriever, relevance
from vectorstore import database


def chunk(score, title="Road paper"):
    return {"rerank_score": score, "title": title, "paper_title": title,
            "text": "roads", "page_number": 1, "chunk_index": 0}


def llm(verdict):
    text = json.dumps({"verdict": verdict, "reason": "r"})
    return NS(choices=[NS(message=NS(content=text))])


PAPER = {"title": "Breast ultrasound segmentation", "authors": ["A"],
         "year": 2024, "doi": "10.1/x", "sources": ["arXiv"],
         "source": "arXiv", "pdf_url": "http://arxiv.org/pdf/1", "id": "1"}


class Flow(unittest.TestCase):

    def run_ask(self, scores, verdicts, papers=(), errors=(), added=0,
                status="Full text indexed", discover=True):
        def ingest(found, notify):
            for paper in found:
                paper["status"] = status
            return added

        with mock.patch.object(assistant, "search_with_reranking",
                               side_effect=[[chunk(s)] for s in scores]), \
             mock.patch.object(relevance, "generate_with_retry",
                               side_effect=[llm(v) for v in verdicts]) as judge, \
             mock.patch.object(assistant, "find_papers",
                               return_value=([dict(p) for p in papers],
                                             list(errors))) as search, \
             mock.patch.object(assistant, "ingest_papers", side_effect=ingest), \
             mock.patch.object(assistant, "library_titles",
                               return_value=["Road paper"]), \
             mock.patch.object(assistant, "generate_answer",
                               return_value={"answer": "a"}) as answer:
            outcome = assistant.ask("q", discover, notify=lambda _: None)
        return outcome, search.called, answer.called, judge.call_count

    def test_relevant_library_is_answered_without_search(self):
        out, searched, answered, _ = self.run_ask([0.8], ["SUFFICIENT"])
        self.assertEqual((out["status"], searched, answered),
                         ("ANSWERED", False, True))

    def test_off_topic_skips_judge_and_searches(self):
        out, searched, answered, judged = self.run_ask([0.008], [])
        self.assertEqual((searched, answered, judged), (True, False, 0))
        self.assertEqual(out["status"], "NO_PAPERS_FOUND")

    def test_discovery_then_answer(self):
        out, _, answered, _ = self.run_ask(
            [0.008, 0.9], ["SUFFICIENT"], papers=[PAPER], added=1)
        self.assertEqual((out["status"], answered), ("ANSWERED", True))
        self.assertIn("No passage is close", out["first_reason"])

    def test_partial_triggers_search_and_abstains(self):
        out, searched, answered, _ = self.run_ask(
            [0.6, 0.6], ["PARTIAL", "PARTIAL"], papers=[PAPER], added=1)
        self.assertEqual((out["status"], searched, answered),
                         ("STILL_INSUFFICIENT", True, False))

    def test_no_pdf(self):
        out, _, answered, _ = self.run_ask(
            [0.01], [], papers=[PAPER], status="Abstract only: no PDF link")
        self.assertEqual((out["status"], answered), ("NO_FULL_TEXT", False))

    def test_failed_source_is_not_reported_as_no_papers(self):
        out, *_ = self.run_ask([0.01], [], errors=["OpenAlex: 429"])
        self.assertEqual(out["status"], "SEARCH_FAILED")

    def test_discovery_switched_off(self):
        out, searched, *_ = self.run_ask([0.01], [], discover=False)
        self.assertEqual((out["status"], searched), ("NOT_IN_LIBRARY", False))

    def test_judge_failure_raises(self):
        bad = NS(choices=[NS(message=NS(content="no idea"))])
        with mock.patch.object(relevance, "generate_with_retry",
                               return_value=bad):
            with self.assertRaises(RuntimeError):
                relevance.assess_relevance("q", [chunk(0.9)])


class Sources(unittest.TestCase):

    def test_api_failures_raise(self):
        boom = requests.exceptions.ConnectionError("down")
        with mock.patch.object(requests, "get", side_effect=boom), \
             mock.patch.object(semantic_scholar.time, "sleep"), \
             contextlib.redirect_stdout(io.StringIO()):
            for search in (openalex.search_openalex,
                           semantic_scholar.search_semantic_scholar):
                with self.assertRaises(RuntimeError):
                    search("x")

    def test_one_failed_source_is_recorded(self):
        with mock.patch.object(auto_ingest, "search_openalex",
                               side_effect=RuntimeError("429")), \
             mock.patch.object(auto_ingest, "search_semantic_scholar",
                               return_value=[]), \
             mock.patch.object(auto_ingest, "search_arxiv",
                               return_value=[]):
            papers, errors = auto_ingest.find_papers("breast ultrasound")
        self.assertEqual((papers, len(errors)), ([], 1))

    def test_downloader_saves_the_whole_file(self):
        parts = [b"%PDF-" + b"a" * 100, b"b" * 100]

        class Response:
            url = "https://example.org/p.pdf"
            used = False

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self):
                pass

            def iter_content(self, chunk_size):
                # Like a chunked download: a second iterator gets nothing.
                if not self.used:
                    self.used = True
                    yield from parts

        with tempfile.TemporaryDirectory() as folder, \
             mock.patch.object(pdf_downloader, "RAW_PAPERS_DIR", Path(folder)), \
             mock.patch.object(pdf_downloader.requests, "get",
                               return_value=Response()):
            result = pdf_downloader.download_pdf(
                {"title": "p", "pdf_url": Response.url})
        self.assertEqual(result["file_size"], 205)


class Export(unittest.TestCase):

    def test_csv_and_bibtex(self):
        paper = {**PAPER, "title": "=Breast {US}"}
        self.assertIn("'=Breast", to_csv([paper]))
        entry = to_bibtex([paper])
        self.assertIn("title = {=Breast US}", entry)
        self.assertIn("https://doi.org/10.1/x", entry)


class Ingestion(unittest.TestCase):

    def test_ingest_once_then_skip_duplicate(self):
        pages = {"pages": [{"page_number": 1, "text": "breast " * 600}]}

        def embed(chunks, title):
            return [{**c, "embedding": [0.1] * 768} for c in chunks]

        with tempfile.TemporaryDirectory() as folder, \
             mock.patch.object(database, "VECTOR_DB_PATH", Path(folder)), \
             mock.patch.object(bm25_retriever, "VECTOR_DB_PATH", Path(folder)), \
             mock.patch.object(auto_ingest, "download_pdf", return_value={
                 "success": True, "file_path": "x.pdf"}), \
             mock.patch.object(auto_ingest, "load_pdf", return_value=pages), \
             mock.patch.object(auto_ingest, "generate_embeddings",
                               side_effect=embed), \
             mock.patch.object(auto_ingest.time, "sleep"), \
             contextlib.redirect_stdout(io.StringIO()):

            client = database.get_qdrant_client()
            database.create_collection(client)
            client.close()

            first, again = dict(PAPER), dict(PAPER)
            self.assertEqual(auto_ingest.ingest_papers([first]), 1)
            count = len(bm25_retriever.load_chunks())
            self.assertEqual(auto_ingest.ingest_papers([again]), 0)
            self.assertEqual(len(bm25_retriever.load_chunks()), count)

        self.assertEqual(again["status"], "Already in your library")
        self.assertTrue(first["pdf_url"].startswith("https://"))

    def test_embedding_waits_and_retries(self):
        limit = RuntimeError("429 RESOURCE_EXHAUSTED Please retry in 55.6s.")
        calls = [limit, [1] * 20, [2] * 5]
        with mock.patch.object(auto_ingest, "generate_embeddings",
                               side_effect=calls), \
             mock.patch.object(auto_ingest.time, "sleep") as sleep:
            out = auto_ingest.embed_paced([{}] * 25, "t")
        self.assertEqual(len(out), 25)
        self.assertIn(57.6, [round(c.args[0], 1) for c in sleep.call_args_list])

    def test_daily_limit_is_not_retried(self):
        error = RuntimeError("429 EmbedContentRequestsPerDay")
        with mock.patch.object(auto_ingest, "generate_embeddings",
                               side_effect=error) as embed, \
             mock.patch.object(auto_ingest.time, "sleep"):
            with self.assertRaises(RuntimeError):
                auto_ingest.embed_paced([{}], "t")
        self.assertEqual(embed.call_count, 1)

    def test_scanned_pdf_is_not_called_indexed(self):
        with mock.patch.object(auto_ingest, "indexed_identities",
                               return_value=set()), \
             mock.patch.object(auto_ingest, "download_pdf", return_value={
                 "success": True, "file_path": "x.pdf"}), \
             mock.patch.object(auto_ingest, "load_pdf", return_value={
                 "pages": [{"page_number": 1, "text": ""}]}):
            paper = dict(PAPER)
            self.assertEqual(auto_ingest.ingest_papers([paper]), 0)
        self.assertTrue(paper["status"].startswith("Not indexed"))


if __name__ == "__main__":
    unittest.main()
