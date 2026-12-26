# PaperTrail AI

A research-paper assistant. It finds papers, indexes their text, and answers
questions with citations to the paper, page and passage.

## Features

- Paper search across OpenAlex, arXiv and Semantic Scholar, with duplicate removal
- PDF text extraction (pypdf), cleaning and chunking with page metadata
- Hybrid retrieval: Qdrant vector search + BM25, merged with Reciprocal Rank Fusion
- Cohere reranking
- Answers generated with `openai/gpt-oss-120b` on Groq
- Citation checking and claim-level faithfulness evaluation
- Streamlit demo

## How it works

```mermaid
flowchart LR
    A[PDF] --> B[Extract, clean, chunk] --> C[Gemini embeddings] --> D[(Qdrant)]
    Q[Question] --> E[Vector search + BM25] --> F[RRF] --> G[Cohere rerank] --> H[Groq answer] --> I[Citation check]
    D --> E
```

The paper search modules in `research/` are separate from the demo, which
answers from papers that are already indexed.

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
```

The paper database is not included in the repository. Index your own papers
with the scripts in `ingestion/`, `embeddings/` and `vectorstore/`.

## Run

```powershell
streamlit run app.py
```

Run the evaluation (uses API quota; stop the app first):

```powershell
python -m unittest evaluation.test_faithfulness   # offline, no API calls
python -m evaluation.evaluate
```

## Results

Evaluation method v2, benchmark v1.1: 5 questions over 2 road-extraction papers.

| Metric | Result |
|---|---|
| Precision@6 | 70% |
| Recall@6 | 93.33% |
| Mean Reciprocal Rank | 1.0 |
| Citation validity | 100% |
| Citation coverage | 83.33% |
| Faithfulness | 100% (see note) |

**Note on faithfulness:** four questions were judged in the full run. The fifth
failed there and was re-judged from its saved answer after a fix to the
evaluator. The other metrics come from the full run.

## Limitations

- Very small test set; all five questions target one of the two papers.
- Faithfulness is judged by the same model that writes the answers. It is an
  estimate, not ground truth.
- A valid citation means the cited passage was retrieved, not that it supports
  every sentence before it.
