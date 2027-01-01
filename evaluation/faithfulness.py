"""
Claim-level faithfulness evaluation (method v2).

The code, not the judge, fixes the scoring units: the answer is split
into sentences. For each sentence the judge lists atomic propositions,
each an exact span of that sentence, with its own verdict.

Sentence verdict (derived here, so the three cases cannot overlap):
  UNSUPPORTED          no proposition is supported, or the central
                       proposition is contradicted by the context
  SUPPORTED            every proposition is supported
  PARTIALLY_SUPPORTED  anything else

Scores, where S is the number of factual sentences, n_i the number of
propositions in sentence i and k_i the number supported:
  faithfulness  = 100 * (1/S) * sum(k_i / n_i)   (credit 0 if the
                  central proposition is contradicted)
  strict        = 100 * (SUPPORTED sentences) / S
  proposition   = 100 * sum(k_i) / sum(n_i)

These are an LLM judge's estimates, not ground truth.
"""

import json
import re
import unicodedata

from generation.rag_chain import generate_with_retry


# Token limits for both faithfulness calls live only here.
JUDGE_MAX_COMPLETION_TOKENS = 2200
VERIFIER_MAX_COMPLETION_TOKENS = 1200
# Long answers need a longer reply. The ceiling keeps one call within
# Groq's per-minute token limit.
JUDGE_TOKENS_PER_SENTENCE = 450
JUDGE_TOKENS_CEILING = 4500

# Share of a sentence's content words the propositions must cover.
MIN_WORD_COVERAGE = 0.8

STOPWORDS = frozenset("""a an the and or but of to in on at by for with from as
is are was were be been being it its this that these those which who whose
then than thus also so such into onto their they them he she we our his her
while where when there here thereby therefore""".split())


def normalize_text(text: str) -> str:
    """Lowercase, unify punctuation and whitespace, keep word boundaries."""

    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFKC", text).casefold()

    # Drop reference markers such as [5], [3, 7] or [SOURCE 2].
    text = re.sub(
        r"\[\s*(?:source\s*)?\d+(?:\s*[,\u2013-]\s*\d+)*\s*\]", " ", text
    )

    text = re.sub(r"[^\w\s]", " ", text)

    return re.sub(r"\s+", " ", text).strip()


def strip_citations(answer: str) -> str:
    """Remove answer citations; citation_validator checks those."""

    return re.sub(
        r"[ \t]*\[[^\[\]]*Chunk\s*\d+[^\[\]]*\]", "", answer
    ).strip()


def format_context(retrieved_chunks: list) -> str:
    parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        if not isinstance(chunk, dict):
            continue

        text = chunk.get("text", "")
        if not isinstance(text, str) or not text.strip():
            continue

        title = chunk.get("paper_title") or chunk.get("title") or "Unknown Paper"

        parts.append(
            f"[SOURCE {index}] {title}; page {chunk.get('page_number', 'Unknown')}; "
            f"chunk {chunk.get('chunk_index', 'Unknown')}\n{text.strip()}"
        )

    if not parts:
        raise ValueError("Retrieved chunks contain no usable text.")

    return "\n\n".join(parts)


def split_answer_sentences(answer: str) -> list:
    """
    Split only meaningful answer content into sentence-level units.

    Ignore Markdown headings, standalone bold headings,
    citation references, and structural lead-ins.
    """
    if not isinstance(answer, str) or not answer.strip():
        return []

    # Remove Markdown headings and standalone bold headings.
    cleaned_lines = []

    for line in answer.splitlines():
        line = line.strip()

        if not line:
            continue

        if re.match(r"^#{1,6}\s+", line):
            continue

        if re.fullmatch(r"\*\*.*?\*\*", line):
            continue

        cleaned_lines.append(line)

    cleaned = "\n".join(cleaned_lines)

    # Remove citation references such as:
    # [Paper Title, p. 1, Chunk 4]
    cleaned = re.sub(r"\[[^\[\]]*\]", " ", cleaned)

    # Remove Markdown emphasis markers.
    cleaned = re.sub(r"\*\*|__", "", cleaned)
    cleaned = re.sub(r"(?<!\*)\*(?!\*)", "", cleaned)

    # Remove common list markers.
    cleaned = re.sub(r"(?m)^\s*[-*]\s+", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*\d+[.)]\s+", "", cleaned)

    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)

    units = []

    for paragraph in re.split(r"\n+", cleaned):
        paragraph = paragraph.strip()

        if not paragraph:
            continue

        # A colon-ending line introducing a list or explanation
        # is structural, not necessarily an independent factual claim.
        if paragraph.endswith(":"):
            continue

        pieces = re.split(
            r"(?<=[.!?])\s+(?=[A-Z0-9(])",
            paragraph
        )

        for piece in pieces:
            piece = piece.strip()

            if not piece:
                continue

            # Ignore citation-only or non-factual fragments.
            if not re.search(r"[a-zA-Z]{2,}", piece):
                continue

            units.append(piece)

    return units


def build_faithfulness_prompt(answer: str, retrieved_chunks: list) -> str:
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Generated answer cannot be empty.")

    if not retrieved_chunks:
        raise ValueError("Retrieved context cannot be empty.")

    sentences = split_answer_sentences(strip_citations(answer))
    numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(sentences, start=1))

    return f"""Judge the numbered sentences using ONLY the research context.

For every sentence id, list its atomic propositions: the smallest
statements that can each be checked on their own.
- "text" is an exact continuous span copied from that numbered sentence,
  never from the research context. Source wording goes in "evidence" only.
- Together the spans must cover the whole sentence, including numbers,
  causes and purposes. Do not invent or reword claims.
- "verdict" is exactly one of:
    SUPPORTED     the context establishes all of this proposition
    UNSUPPORTED   the context does not adequately establish it
    CONTRADICTED  the context states something incompatible
- "central" is true for the sentence's main proposition only.
- "evidence" is one short, exact, continuous quotation from a single
  source for SUPPORTED, otherwise an empty string.
If a sentence states no fact at all, give it "non_factual": true and an
empty propositions list.

Return JSON only:
{{"sentences": [{{"id": 1, "non_factual": false, "propositions": [
  {{"text": "span", "verdict": "SUPPORTED", "central": true,
    "evidence": "quotation"}}]}}]}}

RESEARCH CONTEXT
{format_context(retrieved_chunks)}

SENTENCES
{numbered}
"""


def parse_json_object(response_text: str, list_key: str) -> dict:
    if not response_text or not response_text.strip():
        raise ValueError("Empty response from faithfulness evaluator.")

    text = re.sub(r"^```(?:json)?\s*", "", response_text.strip(), flags=re.I)
    text = re.sub(r"\s*```$", "", text)

    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON response: {error}") from error

    if not isinstance(data, dict) or not isinstance(data.get(list_key), list):
        raise ValueError(f"Response must be an object with a '{list_key}' list.")

    return data


def parse_judge_response(response_text: str) -> dict:
    return parse_json_object(response_text, "sentences")


def token_positions(span_tokens: list, sentence_tokens: list) -> set:
    """Positions of the sentence covered by a whole-word span."""

    size = len(span_tokens)
    positions = set()

    for start in range(len(sentence_tokens) - size + 1):
        if size and sentence_tokens[start:start + size] == span_tokens:
            positions.update(range(start, start + size))

    return positions


def sentence_coverage(sentence: str, spans: list) -> dict:
    """
    A sentence is covered when the spans include every number, at least
    MIN_WORD_COVERAGE of its content words, and leave no run of three
    or more content words unchecked. This cannot prove that every idea
    was judged; it only rejects clear omissions.
    """

    tokens = normalize_text(sentence).split()
    covered = set()

    for span in spans:
        covered |= token_positions(normalize_text(span).split(), tokens)

    content = [i for i, t in enumerate(tokens) if t not in STOPWORDS]
    missing = [i for i in content if i not in covered]

    longest = run = 0
    for i in content:
        run = run + 1 if i not in covered else 0
        longest = max(longest, run)

    ratio = 1 - len(missing) / len(content) if content else 1.0

    complete = (
        bool(spans)
        and ratio >= MIN_WORD_COVERAGE
        and longest < 3
        and not any(any(c.isdigit() for c in tokens[i]) for i in missing)
    )

    return {
        "word_coverage": round(ratio, 2),
        "missing_words": [tokens[i] for i in missing],
        "complete": complete
    }


def validate_judgement(data: dict, sentences: list) -> tuple:
    """Return (claims, coverage) or raise ValueError."""

    by_id = {}

    for item in data["sentences"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), int):
            raise ValueError("Every sentence entry needs an integer id.")
        if item["id"] in by_id or not 1 <= item["id"] <= len(sentences):
            raise ValueError(f"Duplicate or unknown sentence id {item['id']}.")
        by_id[item["id"]] = item

    absent = [i for i in range(1, len(sentences) + 1) if i not in by_id]
    if absent:
        raise ValueError(f"Claim coverage failed: sentence ids {absent} are missing.")

    claims, skipped, details = [], [], []

    for number, sentence in enumerate(sentences, start=1):
        item = by_id[number]
        propositions = item.get("propositions", [])

        if not isinstance(propositions, list):
            raise ValueError(f"Sentence {number}: propositions must be a list.")

        if item.get("non_factual") is True and not propositions:
            content = [
                t for t in normalize_text(sentence).split() if t not in STOPWORDS
            ]
            if len(content) > 8 or any(c.isdigit() for c in sentence):
                raise ValueError(
                    f"Sentence {number} looks factual and cannot be skipped."
                )
            skipped.append(sentence)
            continue

        tokens = normalize_text(sentence).split()
        cleaned, seen = [], set()

        for proposition in propositions:
            if not isinstance(proposition, dict):
                raise ValueError(f"Sentence {number}: invalid proposition.")

            text = str(proposition.get("text", "")).strip()
            verdict = str(proposition.get("verdict", "")).strip().upper()
            key = normalize_text(text)

            if not token_positions(key.split(), tokens):
                raise ValueError(
                    f"Sentence {number}: {text!r} is not an exact span of it. "
                    f"Copy 'text' only from this sentence: {sentence!r}"
                )
            if verdict not in {"SUPPORTED", "UNSUPPORTED", "CONTRADICTED"}:
                raise ValueError(f"Sentence {number}: invalid verdict {verdict!r}.")

            # A repeated span must not count twice.
            if key in seen:
                raise ValueError(f"Sentence {number}: duplicate proposition {text!r}.")
            seen.add(key)

            cleaned.append({
                "text": text,
                "verdict": verdict,
                "central": proposition.get("central") is True,
                "evidence": str(proposition.get("evidence") or "").strip()
            })

        coverage = sentence_coverage(sentence, [p["text"] for p in cleaned])
        details.append({"sentence_number": number, **coverage})

        if not coverage["complete"]:
            raise ValueError(
                f"Claim coverage failed for sentence {number}; words not "
                f"covered by any proposition: {coverage['missing_words']}"
            )

        claims.append({"claim": sentence, "propositions": cleaned})

    return claims, {
        "total_answer_sentences": len(sentences),
        "factual_sentences": len(claims),
        "non_factual_sentences": skipped,
        "sentences": details,
        "coverage_complete": True
    }


def request_completion(messages: list, max_tokens: int) -> str:
    response = generate_with_retry(
        messages=messages,
        max_completion_tokens=max_tokens,
        reasoning_effort="low"
    )

    if not response or not response.choices:
        raise ValueError("Groq returned no completion choices.")

    choice = response.choices[0]

    if choice.finish_reason == "length":
        raise ValueError("Faithfulness response was truncated.")

    if choice.finish_reason not in ("stop", None):
        raise ValueError(f"Unexpected finish reason: {choice.finish_reason}")

    if getattr(choice.message, "refusal", None):
        raise ValueError("Groq refused the faithfulness evaluation.")

    return choice.message.content or ""


def semantic_verify_claims(pending: list, retrieved_chunks: list) -> dict:
    """
    One second-pass call for propositions that exact matching cannot
    settle. Returns {id: {"verdict", "reason"}}. A failed call, or one
    that skips any id, raises RuntimeError.
    """

    if not pending:
        return {}

    prompt = f"""For each proposition decide, using ONLY the context:
SUPPORTED (the context directly establishes all of it),
NOT_SUPPORTED, or UNCERTAIN. Topical similarity is not support.
The "sentence" is there only to resolve words such as "it".

PROPOSITIONS
{json.dumps(pending, ensure_ascii=False)}

CONTEXT
{format_context(retrieved_chunks)}

Return JSON only:
{{"results": [{{"id": 1, "verdict": "SUPPORTED", "reason": "short"}}]}}
"""

    try:
        raw = request_completion(
            [
                {"role": "system", "content": "You are a conservative evidence "
                 "verifier. Return valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            VERIFIER_MAX_COMPLETION_TOKENS
        )
        results = parse_json_object(raw, "results")["results"]
    except Exception as error:
        raise RuntimeError(f"Semantic evidence check failed: {error}") from error

    verified = {}

    for item in results:
        if not isinstance(item, dict):
            continue
        verdict = str(item.get("verdict", "")).strip().upper()
        if verdict in {"SUPPORTED", "NOT_SUPPORTED", "UNCERTAIN"}:
            # The model may return ids as "1" instead of 1.
            try:
                number = int(item.get("id"))
            except (TypeError, ValueError):
                continue

            verified[number] = {
                "verdict": verdict,
                "reason": str(item.get("reason", "")).strip()
            }

    missing = sorted({item["id"] for item in pending} - set(verified))

    if missing:
        raise RuntimeError(
            "Semantic evidence check failed: no valid decision for ids "
            f"{missing}. Response began: {raw[:300]!r}"
        )

    return verified


def find_exact_quote(proposition: dict, retrieved_chunks: list):
    """
    Source of a continuous, whole-word quotation match, or None. Every
    number in the proposition must also occur in that chunk.
    """

    quote = normalize_text(proposition["evidence"])

    if len(quote.split()) < 3:
        return None

    numbers = {
        t for t in normalize_text(proposition["text"]).split() if t.isdigit()
    }

    for chunk in retrieved_chunks:
        context = normalize_text(chunk.get("text", ""))

        if f" {quote} " in f" {context} " and numbers <= set(context.split()):
            return {
                "paper_title": chunk.get("paper_title")
                or chunk.get("title") or "Unknown Paper",
                "page_number": chunk.get("page_number"),
                "chunk_index": chunk.get("chunk_index")
            }

    return None


def verify_claim_evidence(claims: list, retrieved_chunks: list) -> list:
    """
    Give every proposition a "supported" value of True, False or None
    (unverified) and derive each sentence verdict.

    - SUPPORTED with an exact quote: accepted (exact_quote).
    - SUPPORTED without one: the verifier decides.
    - UNSUPPORTED / CONTRADICTED: the verifier must agree; if it finds
      support or is unsure, the proposition is left unverified.
    """

    pending, index = [], {}

    for claim in claims:
        for proposition in claim["propositions"]:
            source = None
            if proposition["verdict"] == "SUPPORTED":
                source = find_exact_quote(proposition, retrieved_chunks)

            if source:
                proposition.update(
                    supported=True,
                    verification_method="exact_quote",
                    verification_source=source
                )
            else:
                number = len(pending) + 1
                index[number] = proposition
                pending.append({
                    "id": number,
                    "proposition": proposition["text"],
                    "sentence": claim["claim"]
                })

    results = semantic_verify_claims(pending, retrieved_chunks)

    for number, proposition in index.items():
        result = results[number]
        judged_supported = proposition["verdict"] == "SUPPORTED"

        if result["verdict"] == "SUPPORTED" and judged_supported:
            supported, method = True, "semantic_entailment"
        elif result["verdict"] == "NOT_SUPPORTED":
            supported, method = False, "semantic_not_supported"
        else:
            supported, method = None, "inconclusive"
            print(
                f"\nInconclusive (judge: {proposition['verdict']}, "
                f"verifier: {result['verdict']}): {proposition['text']}"
            )

        proposition.update(
            supported=supported,
            verification_method=method,
            verifier_verdict=result["verdict"],
            verification_reason=result["reason"]
        )

    for claim in claims:
        items = claim["propositions"]
        contradicted = any(
            p["central"] and p["verdict"] == "CONTRADICTED"
            and p["supported"] is False for p in items
        )

        if contradicted or all(p["supported"] is False for p in items):
            verdict = "UNSUPPORTED"
        elif all(p["supported"] is True for p in items):
            verdict = "SUPPORTED"
        elif any(p["supported"] is None for p in items):
            verdict = "UNVERIFIED"
        else:
            verdict = "PARTIALLY_SUPPORTED"

        claim["verdict"] = verdict
        claim["central_contradicted"] = contradicted
        claim["supported_parts"] = [p["text"] for p in items if p["supported"] is True]
        claim["unsupported_parts"] = [p["text"] for p in items if p["supported"] is False]
        claim["evidence"] = " | ".join(
            p["evidence"] for p in items if p["supported"] is True and p["evidence"]
        ) or "No supporting evidence found"

    return claims


def calculate_faithfulness(claims: list) -> dict:
    """See the module docstring for the formulas."""

    def mean_credit(unverified_counts: int):
        credits = []
        for claim in claims:
            if claim["central_contradicted"]:
                credits.append(0.0)
                continue
            values = [p["supported"] for p in claim["propositions"]]
            good = sum(v is True for v in values)
            good += unverified_counts * sum(v is None for v in values)
            credits.append(good / len(values))
        return round(100 * sum(credits) / len(credits), 2) if credits else None

    def of(verdict):
        return [c for c in claims if c["verdict"] == verdict]

    propositions = [p for c in claims for p in c["propositions"]]
    supported = sum(p["supported"] is True for p in propositions)
    unverified = sum(p["supported"] is None for p in propositions)

    if not claims:
        status = "NO_CLAIMS"
    elif unverified:
        status = "INCONCLUSIVE"
    else:
        status = "EVALUATED"

    final = status == "EVALUATED"

    return {
        "total_claims": len(claims),
        "supported_claims": len(of("SUPPORTED")),
        "partially_supported_claims": len(of("PARTIALLY_SUPPORTED")),
        "unsupported_claims_count": len(of("UNSUPPORTED")),
        "unverified_claims": len(of("UNVERIFIED")),
        "total_claim_components": len(propositions),
        "supported_claim_components": supported,
        "unverified_claim_components": unverified,
        "faithfulness_score": mean_credit(0) if final else None,
        "strict_faithfulness_score": (
            round(100 * len(of("SUPPORTED")) / len(claims), 2) if final else None
        ),
        "proposition_support_rate": (
            round(100 * supported / len(propositions), 2) if final else None
        ),
        "score_lower_bound": mean_credit(0),
        "score_upper_bound": mean_credit(1),
        "status": status,
        "supported_claim_details": of("SUPPORTED"),
        "partially_supported_claim_details": of("PARTIALLY_SUPPORTED"),
        "unsupported_claim_details": of("UNSUPPORTED"),
        "unverified_claim_details": of("UNVERIFIED")
    }


def is_rate_limit_error(error: Exception) -> bool:
    """
    Detect Groq/API rate-limit errors.
    """

    status_code = getattr(
        error,
        "status_code",
        None
    )

    message = str(error).lower()

    return (
        status_code == 429
        or "rate_limit_exceeded" in message
        or "tokens per day" in message
        or "rate limit reached" in message
    )


def judge_token_limit(sentence_count: int) -> int:
    return min(
        JUDGE_TOKENS_CEILING,
        max(JUDGE_MAX_COMPLETION_TOKENS,
            JUDGE_TOKENS_PER_SENTENCE * sentence_count)
    )


def get_judge_result(
    messages: list,
    sentences: list,
    max_attempts: int = 2
) -> tuple:
    """Call the judge; retry only when its response fails validation."""

    if max_attempts <= 0:
        raise ValueError("max_attempts must be positive.")

    current = list(messages)
    last_error = None

    for attempt in range(1, max_attempts + 1):
        try:
            print(f"Faithfulness judge attempt {attempt}/{max_attempts}...")

            raw = request_completion(
                current, judge_token_limit(len(sentences))
            )

            return validate_judgement(parse_judge_response(raw), sentences)

        except ValueError as error:
            last_error = error
            print("\nInvalid faithfulness response:", error)

            current = list(messages) + [{
                "role": "user",
                "content": (
                    f"A previous response failed validation: {error}\n"
                    "Return the complete JSON for EVERY sentence id, with "
                    "exact spans and only the verdicts SUPPORTED, "
                    "UNSUPPORTED or CONTRADICTED."
                )
            }]

        except Exception as error:
            if is_rate_limit_error(error):
                raise RuntimeError(
                    "Faithfulness evaluation stopped: Groq rate limit "
                    f"reached. Details: {error}"
                ) from error
            raise

    raise RuntimeError(
        f"Faithfulness evaluation failed after {max_attempts} attempts. "
        f"Last error: {last_error}"
    )


def evaluate_faithfulness(answer: str, retrieved_chunks: list) -> dict:
    """Evaluate one answer and return the report used by evaluate.py."""

    if not answer or not answer.strip():
        raise ValueError("Answer cannot be empty.")

    if not retrieved_chunks:
        raise ValueError("Retrieved chunks cannot be empty.")

    print("\nEvaluating answer faithfulness...")

    sentences = split_answer_sentences(strip_citations(answer))

    if not sentences:
        report = calculate_faithfulness([])
        report["claim_coverage"] = {"total_answer_sentences": 0}
        return report

    messages = [
        {
            "role": "system",
            "content": "You are a strict academic RAG faithfulness evaluator. "
                       "Use only the supplied context. Return one JSON object."
        },
        {
            "role": "user",
            "content": build_faithfulness_prompt(answer, retrieved_chunks)
        }
    ]

    claims, coverage = get_judge_result(messages, sentences)
    claims = verify_claim_evidence(claims, retrieved_chunks)

    report = calculate_faithfulness(claims)
    report["claim_coverage"] = coverage

    return report


# --------------------------------------------------
# 10. Standalone testing
# --------------------------------------------------

if __name__ == "__main__":

    sample_context = [
        {
            "paper_title": "Sample Road Extraction Paper",
            "page_number": 1,
            "chunk_index": 1,
            "text": (
                "The proposed network uses a pretrained "
                "ResNet-34 encoder and a U-Net decoder. "
                "Skip connections combine encoder and "
                "decoder features."
            )
        }
    ]

    sample_answer = """
    The network uses a pretrained ResNet-34 encoder.

    It uses a U-Net decoder with skip connections.

    The model was trained using 10 million satellite images.
    """

    try:

        report = evaluate_faithfulness(
            answer=sample_answer,
            retrieved_chunks=sample_context
        )

        print(
            "\nFAITHFULNESS EVALUATION REPORT"
        )

        print("=" * 60)

        print(
            "Total Claims:",
            report["total_claims"]
        )

        print(
            "Supported Claims:",
            report["supported_claims"]
        )

        print(
            "Unsupported Claims:",
            report["unsupported_claims_count"]
        )

        print(
            "Faithfulness Score:",
            (
                f'{report["faithfulness_score"]}%'
                if report["faithfulness_score"] is not None
                else "N/A"
            )
        )

        print(
            "Status:",
            report["status"]
        )

        print(
            "\nSUPPORTED CLAIMS:"
        )

        for claim in report["supported_claim_details"]:

            print("-", claim["claim"])
            print("  Evidence:", claim["evidence"])

        print(
            "\nUNSUPPORTED CLAIMS:"
        )

        for claim in report["unsupported_claim_details"]:

            print("-", claim["claim"])
            print("  Evidence:", claim["evidence"])

    except Exception as error:

        print(
            "\nFaithfulness Evaluation Error:",
            error
        )