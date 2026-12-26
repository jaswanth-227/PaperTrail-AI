# PaperTrail AI

A research assistant that finds academic papers and answers questions with
citations to the paper, page and passage. When its library cannot answer, it
searches online instead of answering from unrelated papers.

## Features

- **Ask a question:** answers from the indexed library with citations
- **Relevance check:** refuses to answer from unrelated or insufficient passages
- **Automatic discovery:** searches OpenAlex, Semantic Scholar and arXiv, indexes
  up to 2 accessible PDFs, then checks again
- **Find papers:** lists papers on a topic, with CSV and BibTeX download
- Hybrid retrieval (Qdrant + BM25 + Reciprocal Rank Fusion) and Cohere reranking
- Claim-level faithfulness evaluation

## How it works

```mermaid
flowchart TD
    Q[Question] --> R[Hybrid retrieval + rerank]
    R --> C{Can the passages answer it?}
    C -- yes --> A[Answer with citations]
    C -- no --> S[Search paper databases]
    S --> P[Download and index PDFs]
    P --> R2[Retrieve and check again]
    R2 -- yes --> A
    R2 -- no --> N[Say so, no answer]
```

The relevance check has two stages: a minimum reranker score of 0.2, then a
model judgment of whether the passages are sufficient.

**Stack:** Python, Streamlit, Groq (`openai/gpt-oss-120b`), Gemini embeddings,
Qdrant, rank-bm25, Cohere, pypdf.

## Setup (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file in the project root (never commit it):

```
GROQ_API_KEY=your_key
GEMINI_API_KEY=your_key
COHERE_API_KEY=your_key
SEMANTIC_SCHOLAR_API_KEY=your_key   # optional
OPENALEX_API_KEY=your_key           # optional, larger allowance
```

The library is not included in the repository. Add papers from the
**Find papers** tab.

```powershell
streamlit run app.py
```

## Tests and evaluation

Stop the app first, because the local database allows one program at a time.

```powershell
python -m unittest test_assistant evaluation.test_faithfulness evaluation.test_auto_eval  # no API calls
python -m evaluation.evaluate              # 5 labelled questions
python -m evaluation.evaluate_relevance    # answer or refuse
python -m evaluation.auto_eval             # generated questions per paper
```

## Results

Single runs on a small library of road-extraction and breast-ultrasound papers.

| Evaluation | Metric | Result |
|---|---|---|
| Answer or refuse (12 questions) | Correct decisions | 12/12 |
| Generated questions (18, 6 papers) | Source passage in top 6 | 88.9% |
| | Source passage ranked first | 72.2% |
| | MRR | 0.79 |
| | Right paper retrieved | 100% |
| Labelled questions (5, road papers) | Precision@6 / Recall@6 | 66.67% / 93.33% |
| | Citation validity / coverage | 100% / 77-82% |
| | Faithfulness | 100% on scored answers; 3-4 of 5 scored per run |

## Limitations

- Test sets are small and may not carry over to other topics.
- Some of the 12 answer-or-refuse questions were also used to choose the score
  threshold, so that result is optimistic.
- The generated questions were not reviewed, and some are ambiguous. They test
  retrieval only.
- Faithfulness is judged by the same model that writes the answers.
- A valid citation means the passage was retrieved, not that it supports every
  sentence.
- Only papers with a downloadable PDF can be indexed, and free API limits slow
  indexing.
