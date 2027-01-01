# 📄 PaperTrail AI: Research Paper Discovery and RAG Assistant

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Poppins&size=26&duration=3500&pause=1000&color=00C4FF&center=true&vCenter=true&width=900&lines=Find+Research+Papers;Ask+Questions%2C+Get+Cited+Answers;Refuses+When+Evidence+Is+Missing;Hybrid+Retrieval+%2B+Reranking" alt="PaperTrail AI" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Streamlit-App-red?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Qdrant-Vector%20DB-orange?style=for-the-badge" alt="Qdrant" />
  <img src="https://img.shields.io/badge/Groq-gpt--oss--120b-blueviolet?style=for-the-badge" alt="Groq" />
  <img src="https://img.shields.io/badge/Status-Prototype-success?style=for-the-badge" alt="Prototype" />
</p>

---

## 🌟 Highlights

- 🔎 **Paper discovery** across OpenAlex, Semantic Scholar and arXiv
- 🤖 **Cited answers** with paper title, page and passage
- 🧠 **Hybrid retrieval:** vector search + BM25 + Reciprocal Rank Fusion + Cohere reranking
- 🚫 **Relevance check** that refuses to answer from unrelated passages
- 📥 **Automatic indexing** of accessible PDFs when the library cannot answer
- 📊 **Own evaluation suite:** retrieval, citations, faithfulness, refusal and correctness

---

# 📖 Overview

Finding relevant papers and checking what they actually say takes a lot of
time during research. A basic RAG system also has a common weakness: it answers
from whatever it has stored, even when that is unrelated to the question.

**PaperTrail AI** finds papers, indexes their full text and answers questions
with citations. Before answering, it checks whether the retrieved passages are
enough. If they are not, it searches online, and if that also fails, it says so.

---

# 🎯 Applications

- 📚 Starting a literature review
- 🧾 Collecting references (CSV and BibTeX)
- ❓ Asking questions across several papers
- 🔬 Comparing methods between studies

---

# 🖥 The Two Tabs

| Tab | You type | You get |
|---|---|---|
| **Ask a question** | A question | An answer with citations |
| **Find papers** | A topic | A list of papers, with CSV/BibTeX download and "Add to my library" |

---

# 🏗 Architecture

```mermaid
flowchart TD
    Q[Question] --> R[Dense + BM25 search]
    R --> F[Reciprocal Rank Fusion]
    F --> K[Cohere rerank]
    K --> C{Can the passages answer it?}
    C -- yes --> A[Answer with citations]
    C -- no --> S[Search paper databases]
    S --> P[Download and index PDFs]
    P --> R2[Retrieve and check again]
    R2 -- yes --> A
    R2 -- no --> N[Say so, no answer]
```

---

# ⚙ Methodology

1. **Ingestion:** pypdf text extraction, cleaning, 1,000-character chunks with
   200 overlap, keeping page numbers.
2. **Embeddings:** Gemini `gemini-embedding-001` (768 dimensions) stored in Qdrant.
3. **Retrieval:** 30 hybrid candidates, reranked to the best 6.
4. **Relevance check:** a minimum reranker score of 0.2, then a model judgment
   of whether the passages are sufficient.
5. **Generation:** `openai/gpt-oss-120b` on Groq, using only the retrieved text.
6. **Validation:** citation checking and optional claim-level faithfulness.

---

# 🧠 Components

| Module | Purpose |
|---|---|
| `research/` | Paper search, PDF download, indexing, export |
| `ingestion/` | PDF extraction, cleaning, chunking |
| `embeddings/`, `vectorstore/` | Gemini embeddings and Qdrant storage |
| `retrieval/` | Dense, BM25, fusion, reranking, relevance check |
| `generation/` | Prompts and answer generation |
| `evaluation/` | Metrics and tests |
| `assistant.py` | Decides: answer, search online or refuse |
| `app.py` | Streamlit interface |

---

# 🚀 Getting Started (Windows PowerShell)

```powershell
git clone https://github.com/jaswanth-227/PaperTrail-AI.git
cd PaperTrail-AI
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

```powershell
streamlit run app.py
```

The library starts empty. Add papers from the **Find papers** tab.

---

# 📊 Results

Measured on a small library of road-extraction and breast-ultrasound papers.

| Evaluation | Metric | Result |
|---|---|---:|
| **Answer or refuse** (12 questions) | Correct decisions | 12/12 |
| **Generated questions** (18, across 6 papers) | Source passage ranked first | 72.2% |
| | Source passage in top 6 | 88.9% |
| | MRR | 0.79 |
| | Right paper retrieved | 100% |
| **Labelled questions** (5, road papers) | Precision@6 | 66.67% |
| | Recall@6 | 93.33% |
| | MRR / Hit Rate@6 | 1.0 / 100% |
| | Citation validity | 100% |
| | Citation coverage | 77-82% |
| | Faithfulness (scored answers; 3-4 of 5 per run) | 100% |
| **Correctness** (same 5, model grader) | Marked correct | 4/5 (1 needs manual check) |

### Reproduce

Stop the app first, because the local database allows one program at a time.

```powershell
python -m unittest test_assistant evaluation.test_faithfulness evaluation.test_auto_eval  # no API calls
python -m evaluation.evaluate
python -m evaluation.evaluate_relevance
python -m evaluation.auto_eval
python -m evaluation.correctness <results_file.csv>
```

The labelled benchmarks expect the original road-extraction and ultrasound
papers to be in the library.

---

# 📂 Repository Structure

```text
PaperTrail-AI
├── app.py
├── assistant.py
├── config.py
├── requirements.txt
├── research/
├── ingestion/
├── embeddings/
├── vectorstore/
├── retrieval/
├── generation/
└── evaluation/
```

---

# ⚠ Limitations

- Test sets are small and may not carry over to other topics.
- Some answer-or-refuse questions were also used to choose the score threshold.
- Faithfulness and correctness are judged by the same model that writes the answers.
- A valid citation means the passage was retrieved, not that it proves every sentence.
- Only papers with a downloadable PDF can be indexed.
- Free API limits slow down indexing and cap daily use.
- Built as a local demo, not for public deployment.

---

# 🔮 Future Work

- Larger, independently written test sets
- Show unsupported sentences in the app
- Choose which papers to ask about
- Hosted vector database and user limits for deployment
- Better handling of tables and figures

---

# 👨‍💻 Author

**Yadurla Jaswanth**

B.Tech, Artificial Intelligence & Machine Learning,
Chaitanya Bharathi Institute of Technology (CBIT)

📧 yadurlajaswanth@gmail.com

🔗 LinkedIn: https://www.linkedin.com/in/jaswanth-yadurla-634290284/

---

# 🙏 Acknowledgements

- OpenAlex, Semantic Scholar and arXiv
- Groq, Google Gemini, Cohere and Qdrant
- Chaitanya Bharathi Institute of Technology (CBIT)

---

<p align="center">
⭐ If you found this useful, please consider giving the repository a star.
<br><br>
Made with ❤️ by <b>Jaswanth Yadurla</b>
</p>
