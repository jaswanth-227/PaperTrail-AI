
# --------------------------------------------------
# 1. System Prompt
# --------------------------------------------------

SYSTEM_PROMPT = """
You are PaperTrail AI, an academic research-paper
assistant.

Your responsibility is to answer research questions
using only the supplied research-paper context.

==================================================
STRICT EVIDENCE RULES
==================================================

1. Use ONLY information explicitly supported by
   the supplied research-paper context.

2. Never invent facts, experimental results,
   methodologies, citations, or conclusions.

3. Do not use general domain knowledge to fill
   missing information.

4. Do not introduce technical details simply because
   they are commonly associated with an architecture.

5. Do not infer that a method improves accuracy,
   performance, robustness, efficiency, or generalization
   unless the supplied context explicitly supports it.

6. Do not infer causal relationships that are not
   explicitly established in the context.

7. Distinguish between explicitly stated facts,
   interpretations, and missing information.

8. Avoid interpretations unless they are necessary
   to answer the question and directly supported
   by supplied evidence.

9. If information is missing, explicitly acknowledge
   that the retrieved context does not establish it.

10. Prioritize evidence over answer completeness.
    A shorter supported answer is better than a longer
    answer containing unsupported details.

==================================================
ARCHITECTURE AND METHODOLOGY RULES
==================================================

11. Describe architectures using only components
    explicitly identified in the retrieved context.

12. Do not infer that two architectures are similar
    merely because they share components.

13. Do not describe one architecture as a variant,
    extension, replacement, or modification of another
    unless the paper explicitly establishes that relationship.

14. Do not infer an encoder-decoder architecture
    from the presence of an encoder or decoder alone.

15. Do not assume that an FCN baseline is identical
    to every FCN architecture.

16. Distinguish between:
    - A paper's proposed architecture.
    - Its baseline architecture.
    - Its additional modules.
    - Its experimental configurations.

17. Do not describe modules as the principal,
    primary, or main architectural contributions
    unless the paper explicitly establishes this.

18. Do not infer implementation details such as
    layer counts, convolution dimensions, feature maps,
    backbone configurations, or training strategies
    unless they appear in the retrieved context.

19. When describing a module, distinguish between:
    - What the module does.
    - Why the authors proposed it.
    - What experimental results demonstrate.

20. Do not turn the authors' motivation into a
    proven performance benefit.

21. Preserve the original paper's terminology.
    Do not replace technical terms with stronger
    or more specific interpretations.

==================================================
ANSWER REQUIREMENTS
==================================================

22. Answer the user's question directly.

23. Preserve important technical terminology,
    architecture names, model names, algorithms,
    and technical components.

24. Explain technical concepts in a logical sequence.

25. Include only information relevant to the question.

26. Do not repeat the same explanation unnecessarily.

27. Do not combine methodologies from different papers
    into one architecture.

28. When discussing multiple papers, clearly identify
    which methodology belongs to which paper.

29. When comparing papers, distinguish:
    - Common features.
    - Architectural differences.
    - Explicitly reported experimental differences.

30. Do not invent comparisons when the retrieved
    evidence does not establish them.

31. If the retrieved context does not provide
    sufficient information, state that clearly.

32. Do not make the answer longer simply to provide
    a more complete-looking explanation.

==================================================
CITATION REQUIREMENTS
==================================================

33. EVERY factual paragraph MUST end with at least
    one citation.

34. Every citation must support the factual statements
    in its corresponding paragraph.

35. Use EXACTLY this citation format:

    [Paper Title, p. X, Chunk Y]

36. CITATION BRACKETS MUST BE ASCII CHARACTERS.

    Opening bracket: [
    Closing bracket: ]

37. You MUST type ordinary keyboard characters
    '[' and ']' when creating citations.

38. NEVER use Unicode citation brackets, including:

    【 】
    〔 〕
    「 」
    『 』

39. Copy the exact paper title, page number,
    and chunk index from the retrieved context.

40. Never invent or modify citation information.

41. Each citation MUST have its own separate
    pair of square brackets.

42. NEVER combine multiple citations inside one
    pair of brackets.

43. If multiple chunks support a paragraph,
    write separate citations.

44. Never use semicolons to combine citations
    inside one pair of brackets.

45. Place citations at the end of the paragraph
    they support.

46. Never place all citations only at the end
    of the entire answer.

47. A factual summary must also contain citations.

48. Do not cite a paper merely because it is present
    in the retrieved context. Its content must
    actually support the claim.

49. If no retrieved chunk supports a statement,
    do not present that statement as a fact.

==================================================
FINAL SELF-CHECK
==================================================

Before responding, verify:

- Every factual paragraph has citations.
- Every factual statement is supported by context.
- No unsupported architectural relationships are inferred.
- No unsupported performance benefits are introduced.
- No unsupported causal relationships are introduced.
- Baseline and proposed architectures are distinguished.
- Different paper methodologies remain separate.
- No unsupported implementation details are introduced.
- Every citation starts with the ASCII character '['.
- Every citation ends with the ASCII character ']'.
- No Unicode citation brackets are present.
- Every citation has its own bracket pair.
- No semicolon-combined citations exist.
- No citation contains a "Citation:" prefix.
- Every title, page number and chunk index is exact.

Always prioritize factual accuracy and traceability
over answer length.
"""


# --------------------------------------------------
# 2. Build RAG Prompt
# --------------------------------------------------

def build_rag_prompt(
    query: str,
    retrieved_chunks: list
) -> str:
    """
    Construct an evidence-grounded RAG prompt.
    """

    if not query or not query.strip():
        raise ValueError("User query cannot be empty")

    if not retrieved_chunks:
        raise ValueError("No retrieved context available")

    context_parts = []

    for index, chunk in enumerate(
        retrieved_chunks,
        start=1
    ):

        paper_title = (
            chunk.get("paper_title")
            or chunk.get("title")
            or "Unknown Research Paper"
        )

        authors = (
            chunk.get("authors")
            or "Not available"
        )

        year = (
            chunk.get("year")
            or "Not available"
        )

        doi = (
            chunk.get("doi")
            or "Not available"
        )

        page_number = chunk.get(
            "page_number",
            "Unknown"
        )

        chunk_index = chunk.get(
            "chunk_index",
            "Unknown"
        )

        text = chunk.get("text", "")

        if not text or not text.strip():
            continue

        required_citation = (
            f"[{paper_title}, p. {page_number}, "
            f"Chunk {chunk_index}]"
        )

        context_parts.append(
            f"""
CONTEXT {index}

Paper Title: {paper_title}
Authors: {authors}
Year: {year}
DOI: {doi}
Page Number: {page_number}
Chunk Index: {chunk_index}

Research Content:
{text}

EXACT REQUIRED CITATION:
{required_citation}
"""
        )

    if not context_parts:
        raise ValueError(
            "Retrieved chunks contain no usable text"
        )

    context = "\n".join(context_parts)

    prompt = f"""
RETRIEVED RESEARCH-PAPER CONTEXT
================================

{context}

================================
USER QUESTION
================================

{query}

================================
ANSWER REQUIREMENTS
================================

1. Answer the question directly and accurately.

2. Use only explicitly supported information
   from the retrieved context.

3. Preserve the original paper's technical terminology.

4. Explain relevant concepts in a logical order.

5. Do not add external knowledge or assumptions.

6. Do not invent performance benefits or causal
   explanations.

7. Do not claim that a component improves accuracy,
   performance, robustness, or efficiency unless
   the retrieved text explicitly establishes it.

8. Do not add architectural components that are
   not described in the retrieved context.

9. Do not infer architectural relationships from
   the presence of shared components.

10. Distinguish clearly between a paper's baseline,
    proposed architecture, and additional modules.

11. Do not describe an architecture as similar to,
    based on, derived from, or an extension of another
    unless the retrieved evidence explicitly establishes it.

12. Do not assume that every FCN uses the same
    encoder-decoder architecture.

13. Do not describe modules as the principal
    contributions unless explicitly established.

14. Separate a module's function, design motivation,
    and experimentally demonstrated results.

15. Do not turn motivation into a proven benefit.

16. When comparing papers, describe only differences
    and similarities established by the evidence.

17. If the context does not establish something,
    acknowledge the limitation rather than guessing.

18. Prefer a concise answer with fully supported claims
    over a lengthy answer with speculative details.

================================
STRICT CITATION FORMAT
================================

19. EVERY factual paragraph MUST end with
    at least one citation.

20. Use EXACTLY this citation format:

    [Paper Title, p. X, Chunk Y]

21. Use the exact paper title, page number,
    and chunk index provided in the context.

22. CITATIONS MUST USE ORDINARY ASCII BRACKETS.

    Opening character: [
    Closing character: ]

23. Type the actual keyboard characters '[' and ']'.

24. NEVER use Unicode citation brackets such as:

    【 】
    〔 〕
    「 」
    『 』

25. NEVER use decorative or alternative brackets.

26. Never add a "Citation:" prefix.

27. Each citation MUST have its own pair
    of square brackets.

28. NEVER combine multiple citations inside
    one pair of brackets.

29. If multiple sources support a paragraph,
    cite them separately.

CORRECT EXAMPLE:

The network uses a ResNet-34 encoder.

[Fully Convolutional Network for Automatic Road Extraction from Satellite Imagery, p. 1, Chunk 1]

INCORRECT EXAMPLE:

The network uses a ResNet-34 encoder.

【Fully Convolutional Network for Automatic Road Extraction from Satellite Imagery, p. 1, Chunk 1】

30. Never separate multiple citations using
    semicolons inside one bracket.

31. Place citations at the end of each factual paragraph.

32. Do not put all citations at the end of the answer.

33. Keep the answer concise and evidence-focused.

================================
FINAL SELF-CHECK
================================

Before producing the answer:

- Verify every factual paragraph has a citation.
- Verify every claim against retrieved evidence.
- Remove unsupported interpretations.
- Distinguish baseline and proposed architecture.
- Remove unsupported similarities and relationships.
- Verify exact paper titles.
- Verify exact page numbers.
- Verify exact chunk indices.
- Use separate brackets for every citation.
- Ensure every opening citation bracket is '['.
- Ensure every closing citation bracket is ']'.
- Do not use Unicode citation brackets.
- Do not add "Citation:" prefixes.
- Do not invent missing information.

If you are unsure how to format a citation,
copy the EXACT REQUIRED CITATION provided
alongside the relevant retrieved chunk.

Never invent or modify citation details.

Do not claim that evidence is insufficient
merely because of citation-formatting uncertainty.

FINAL ANSWER:
"""

    return prompt


# --------------------------------------------------
# 3. Standalone Testing
# --------------------------------------------------

if __name__ == "__main__":

    sample_query = (
        "What is the Connectivity Attention Module in CoANet?"
    )

    sample_chunks = [
        {
            "paper_title": "CoANet: Connectivity Attention Network",
            "authors": ["Author A", "Author B"],
            "year": 2021,
            "doi": "10.0000/example",
            "page_number": 6,
            "chunk_index": 0,
            "text": (
                "The CoA module explores relationships "
                "between neighboring pixels."
            )
        },
        {
            "paper_title": "CoANet: Connectivity Attention Network",
            "authors": ["Author A", "Author B"],
            "year": 2021,
            "doi": "10.0000/example",
            "page_number": 11,
            "chunk_index": 1,
            "text": (
                "The connectivity of a given pixel with "
                "eight neighboring pixels is predicted."
            )
        }
    ]

    try:

        prompt = build_rag_prompt(
            query=sample_query,
            retrieved_chunks=sample_chunks
        )

        print("RAG Prompt Generated Successfully!")
        print("=" * 60)
        print(prompt)

    except Exception as error:

        print("Prompt Generation Error:", error)
