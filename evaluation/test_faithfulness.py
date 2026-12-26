"""Offline tests: python -m unittest evaluation.test_faithfulness

The Groq calls are simulated, so no API tokens are used.
"""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

from evaluation import evaluate as ev
from evaluation import faithfulness as f

CONTEXT = [{
    "paper_title": "Road Paper", "page_number": 2, "chunk_index": 3,
    "text": "The ResNet-34 encoder extracts hierarchical features. "
            "It transfers them to the decoder through skip connections."
}]
FIRST = "The ResNet-34 encoder extracts hierarchical features"
SECOND = "transfers them to the decoder through skip connections"
ANSWER = f"{FIRST} and {SECOND}."
QUOTE = "The ResNet-34 encoder extracts hierarchical features"
QUOTE_2 = "transfers them to the decoder through skip connections"


def prop(text, verdict="SUPPORTED", evidence="", central=False):
    return {"text": text, "verdict": verdict, "evidence": evidence,
            "central": central}


def judged(*sentences):
    return json.dumps({"sentences": [
        {"id": i, "propositions": list(p)}
        for i, p in enumerate(sentences, start=1)
    ]})


def verdicts(*values):
    return json.dumps({"results": [
        {"id": i, "verdict": v, "reason": "r"}
        for i, v in enumerate(values, start=1)
    ]})


def reply(content, finish="stop"):
    return NS(choices=[NS(finish_reason=finish,
                          message=NS(content=content, refusal=None))])


def run(*replies, answer=ANSWER):
    queue = [r if isinstance(r, NS) else reply(r) for r in replies]
    with mock.patch.object(f, "generate_with_retry", side_effect=queue) as api:
        with contextlib.redirect_stdout(io.StringIO()):
            report = f.evaluate_faithfulness(answer, CONTEXT)
    return report, api.call_count


class Faithfulness(unittest.TestCase):

    def test_01_supported(self):
        report, calls = run(judged([prop(FIRST, evidence=QUOTE),
                                    prop(SECOND, evidence=QUOTE_2)]))
        self.assertEqual((report["faithfulness_score"], calls), (100.0, 1))
        source = report["supported_claim_details"][0]["propositions"][0]
        self.assertEqual(source["verification_source"]["chunk_index"], 3)

    def test_02_unsupported(self):
        report, _ = run(judged([prop(FIRST, "UNSUPPORTED"),
                                prop(SECOND, "UNSUPPORTED")]),
                        verdicts("NOT_SUPPORTED", "NOT_SUPPORTED"))
        self.assertEqual(report["faithfulness_score"], 0.0)
        self.assertEqual(report["unsupported_claims_count"], 1)

    def test_03_partial(self):
        report, _ = run(judged([prop(FIRST, evidence=QUOTE),
                                prop(SECOND, "UNSUPPORTED")]),
                        verdicts("NOT_SUPPORTED"))
        self.assertEqual(report["partially_supported_claims"], 1)
        self.assertEqual(report["faithfulness_score"], 50.0)
        self.assertEqual(report["strict_faithfulness_score"], 0.0)

    def test_03b_central_contradiction(self):
        report, _ = run(judged([prop(FIRST, "CONTRADICTED", central=True),
                                prop(SECOND, evidence=QUOTE_2)]),
                        verdicts("NOT_SUPPORTED"))
        self.assertEqual(report["unsupported_claims_count"], 1)
        self.assertEqual(report["faithfulness_score"], 0.0)

    def test_03c_disputed_unsupported_is_inconclusive(self):
        report, _ = run(judged([prop(FIRST, evidence=QUOTE),
                                prop(SECOND, "UNSUPPORTED")]),
                        verdicts("SUPPORTED"))
        self.assertEqual(report["status"], "INCONCLUSIVE")
        self.assertIsNone(report["faithfulness_score"])
        self.assertEqual((report["score_lower_bound"],
                          report["score_upper_bound"]), (50.0, 100.0))

    def test_04_sentence_weighting(self):
        answer = f"{ANSWER} The ResNet-34 encoder extracts hierarchical features."
        report, _ = run(judged([prop(FIRST, evidence=QUOTE),
                                prop(SECOND, "UNSUPPORTED")],
                               [prop(FIRST, evidence=QUOTE)]),
                        verdicts("NOT_SUPPORTED"), answer=answer)
        self.assertEqual(report["faithfulness_score"], 75.0)
        self.assertEqual(report["proposition_support_rate"], 66.67)

    def test_05_missing_proposition(self):
        with self.assertRaisesRegex(RuntimeError, "coverage"):
            run(*[judged([prop(FIRST, evidence=QUOTE)])] * 2)

    def test_06_fragment_cannot_cover(self):
        fragment = judged([prop("The ResNet-34 encoder", evidence=QUOTE)])
        with self.assertRaisesRegex(RuntimeError, "coverage"):
            run(fragment, fragment)
        self.assertFalse(f.sentence_coverage(
            ANSWER, ["The ResNet-34 encoder"])["complete"])

    def test_07_exact_quote(self):
        self.assertIsNotNone(f.find_exact_quote(
            prop(FIRST, evidence=QUOTE), CONTEXT))

    def test_08_punctuation_and_whitespace(self):
        messy = "the  ResNet\u201134 encoder,\nextracts hierarchical features!"
        self.assertIsNotNone(f.find_exact_quote(
            prop(FIRST, evidence=messy), CONTEXT))

    def test_09_joined_words_rejected(self):
        for quote in ("The ResNet34 encoderextracts hierarchical features",
                      "esNet-34 encoder extracts hierarchical"):
            self.assertIsNone(f.find_exact_quote(
                prop(FIRST, evidence=quote), CONTEXT))

    def test_09b_number_not_in_source(self):
        self.assertIsNone(f.find_exact_quote(
            prop("The ResNet-50 encoder", evidence=QUOTE), CONTEXT))

    def test_10_semantic_entailment(self):
        answer = f"{FIRST}."
        report, calls = run(
            judged([prop(FIRST, evidence="features are extracted by it")]),
            verdicts("SUPPORTED"), answer=answer)
        item = report["supported_claim_details"][0]["propositions"][0]
        self.assertEqual(item["verification_method"], "semantic_entailment")
        self.assertEqual(calls, 2)

    def test_10b_verifier_failure(self):
        with self.assertRaisesRegex(RuntimeError, "Semantic"):
            run(judged([prop(FIRST), prop(SECOND)]), reply("", "length"))

    def test_10c_verifier_ids(self):
        judged_two = judged([prop(FIRST), prop(SECOND)])
        as_text = json.dumps({"results": [
            {"id": str(i), "verdict": "SUPPORTED", "reason": "r"}
            for i in (1, 2)
        ]})
        report, _ = run(judged_two, as_text)
        self.assertEqual(report["status"], "EVALUATED")
        with self.assertRaisesRegex(RuntimeError, "no valid decision"):
            run(judged_two, verdicts("SUPPORTED"))

    def test_11_malformed_json(self):
        good = judged([prop(FIRST, evidence=QUOTE),
                       prop(SECOND, evidence=QUOTE_2)])
        report, calls = run("not json", good)
        self.assertEqual((report["status"], calls), ("EVALUATED", 2))
        with self.assertRaises(RuntimeError):
            run("{", "{")

    def test_12_truncated(self):
        with self.assertRaisesRegex(RuntimeError, "truncated"):
            run(reply("{", "length"), reply("{", "length"))

    def test_13_empty_claims(self):
        empty = json.dumps({"sentences": []})
        with self.assertRaisesRegex(RuntimeError, "coverage"):
            run(empty, empty)
        skip = json.dumps({"sentences": [
            {"id": 1, "non_factual": True, "propositions": []}]})
        with self.assertRaisesRegex(RuntimeError, "looks factual"):
            run(skip, skip)
        report, calls = run(answer="## Overview")
        self.assertEqual((report["status"], calls), ("NO_CLAIMS", 0))

    def test_14_invalid_span(self):
        bad = judged([prop("The encoder was trained on COCO", "UNSUPPORTED")])
        with self.assertRaisesRegex(RuntimeError, "exact span"):
            run(bad, bad)


CITATIONS = {
    "total_citations": 1, "valid_citations": 1, "citation_validity": 100.0,
    "status": "ALL_VALID", "total_paragraphs": 1, "cited_paragraphs": 1,
    "citation_coverage": 100.0, "uncited_paragraphs": []
}
CASE = {"id": "T1", "question": "q", "relevant_paper_id": "p",
        "supporting_pages": [2], "expected_keywords": ["encoder"]}
RESULT = {"answer": ANSWER, "citation_report": CITATIONS,
          "retrieved_chunks": [{**CONTEXT[0], "paper_id": "p"}]}


class Pipeline(unittest.TestCase):

    def evaluate(self, judge=None, rag_error=None):
        good = reply(judged([prop(FIRST, evidence=QUOTE),
                             prop(SECOND, evidence=QUOTE_2)]))
        with mock.patch.object(ev, "generate_answer", return_value=RESULT,
                               side_effect=rag_error), \
             mock.patch.object(f, "generate_with_retry",
                               side_effect=judge or [good]), \
             contextlib.redirect_stdout(io.StringIO()):
            return ev.evaluate_question(CASE)

    def test_csv_and_summary(self):
        rows = [self.evaluate(),
                self.evaluate(judge=ValueError("x")),
                self.evaluate(rag_error=RuntimeError("down"))]
        self.assertEqual(
            [r["faithfulness_status"] for r in rows],
            ["EVALUATED", "EVALUATION_FAILED", "NOT_EVALUATED"])

        out = io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.csv"
            with mock.patch.object(ev, "RESULTS_PATH", path), \
                 contextlib.redirect_stdout(out):
                ev.save_results(rows)
                ev.print_summary(rows)
            with open(path, encoding="utf-8", newline="") as file:
                saved = list(csv.DictReader(file))
            self.assertEqual(len(list(Path(folder).glob("*.csv"))), 2)

        details = json.loads(saved[0]["supported_claim_details"])
        self.assertEqual(details[0]["claim"], ANSWER)
        self.assertEqual(saved[0]["total_claim_components"], "2")
        self.assertTrue(json.loads(saved[0]["claim_coverage"]))
        self.assertIn("Successful Executions: 1/2", out.getvalue())
        self.assertIn("Total Test Cases: 1/3", out.getvalue())


if __name__ == "__main__":
    unittest.main()