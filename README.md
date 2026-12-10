<div align="center">

# 📘 Machine Learning Essentials: PDF Chatbot

### A retrieval-augmented chatbot that actually *reads* the book: text, tables, figures and formulas

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.166-009688?logo=fastapi&logoColor=white">
  <img alt="FAISS" src="https://img.shields.io/badge/Vector%20store-FAISS-0467DF">
  <img alt="Gemini" src="https://img.shields.io/badge/LLM-Google%20Gemini-8E75B2?logo=googlegemini&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-64%20passing-brightgreen">
  <img alt="Evaluation" src="https://img.shields.io/badge/evaluation-34%2F34-brightgreen">
</p>

<p>
  <a href="#-quick-start">Quick start</a> •
  <a href="#-api">API</a> •
  <a href="#-how-it-works">How it works</a> •
  <a href="#-design-decisions">Design decisions</a> •
  <a href="#-testing--evaluation">Testing</a> •
  <a href="#-known-limitations">Limitations</a> •
  <a href="ARCHITECTURE.md">Architecture</a>
</p>

</div>

---

## 📌 Overview

This is a **Python + FastAPI** chatbot that answers questions using **only** the 48-page
textbook *Machine Learning Essentials* (9 chapters + appendix, 15 tables, 18 figures,
numbered formulas). Every answer:

- 📍 **cites its sources**: section, PDF page, and the table, figure or equation number;
- 📊 **understands tables and figures**: rows and columns are kept intact, and figures are
  made searchable;
- 🧮 **does the maths in Python** with the book's own formulas, and shows the step-by-step
  working;
- 🚫 **says "I don't know"** when the book has no answer, and **corrects false premises**
  instead of agreeing with them.

It was built for the **NidusLab AI Software Engineer Intern assessment**. A previous chatbot
("Mr. X's") failed four questions. This one answers all four correctly:

| Challenge | Question | Answer | Source returned |
|---|---|---|---|
| 📊 **Tables** | Which algorithms are slow to scale to big data? | k-nearest neighbours and kernel SVM | Table A.1.1, p.47 |
| 🖼️ **Figures** | Loan tree: income above 40k, debt ratio 0.5. Approve? | **No, reject** (0.5 > 0.45) | Figure 7.1.1, p.33 |
| 🧮 **Maths** | House-price model: 70 m², 5 years old. Price? | **$179,500** = 40 + 2.1 × 70 − 1.5 × 5 *(computed in Python)* | §3.2, p.16 |
| 🚫 **Hallucination** | Does ridge regression set weights to exactly zero? | **No**, only lasso does | Table 3.5.1, p.18 |

<div align="center">
  <img src="data/figures/Figure_7.1.1.png" alt="Figure 7.1.1: loan approval decision tree" width="520">
  <br>
  <sub><i>Figure 7.1.1, extracted from the PDF. The chatbot applies the tree's rules to answer the loan question, and the web page shows this figure next to the answer.</i></sub>
</div>

### 📑 Documentation

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Diagrams of PDF → chunks and question → answer, plus a code map |
| [TEST_REPORT.md](TEST_REPORT.md) | 34 evaluation questions, the score, and the mistakes found and fixed |
| [AI_USAGE.md](AI_USAGE.md) | Which AI tools were used, for what, and who did what |

---

## 🚀 Quick start

### Prerequisites

- **Python 3.11 or 3.12**
- A free **Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey)
- About **1.5 GB** of disk space (PyTorch comes with sentence-transformers). The first run
  downloads the ~130 MB embedding model.

### 1. Clone and install

```powershell
git clone <this-repository-url>
cd ml-essentials-pdf-chatbot
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Add your API key

```powershell
Copy-Item .env.example .env           # macOS / Linux: cp .env.example .env
```

Open `.env` and set `GEMINI_API_KEY=...`. The key is read from the environment only, and
`.env` is git-ignored.

### 3. Run

```powershell
uvicorn app.api.main:app --port 8000
```

The first start builds the search index (about 30–60 s). Later starts load it in a few
seconds. When you see `Uvicorn running on http://127.0.0.1:8000`, open:

| | URL |
|---|---|
| 💬 **Web chat** | <http://localhost:8000> |
| 📖 **Interactive API docs** | <http://localhost:8000/docs> |
| ❤️ **Health check** | <http://localhost:8000/health> |

### 🐳 Docker (optional)

```powershell
docker compose up --build             # reads GEMINI_API_KEY from .env, serves on port 8000
```

---

## 🔌 API

### `POST /ask`

This is the endpoint format required by the task.

**Request**
```json
{ "question": "Which algorithms are slow to scale to big data?" }
```

**Response**
```json
{
  "answer": "According to Table A.1.1, the algorithms that are slow to scale to big data are k-nearest neighbours and kernel SVM.",
  "sources": [
    { "section": "A.1 Algorithm Selection Guide", "page": 47, "type": "table", "label": "Table A.1.1" }
  ]
}
```

| Field | Meaning |
|---|---|
| `page` | PDF page number (1–48) |
| `type` | `text`, `table`, `figure` or `formula` |
| `label` | Table, figure or equation number (e.g. `Figure 7.1.1`), or `""` for plain text |
| `sources` | `[]` when the book has no answer (the answer then starts with "I don't know") |

<details>
<summary><b>Example calls (PowerShell / curl)</b></summary>

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/ask -ContentType "application/json" `
  -Body '{"question": "Loan tree: income above 40k, debt ratio 0.5. Approve?"}'
```

```bash
curl -X POST http://localhost:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "Does ridge regression set weights to exactly zero?"}'
```
</details>

### Other endpoints

| Endpoint | Description |
|---|---|
| `POST /ask/detailed` | The same answer, plus the retrieved chunks, calculator calls, timing, token usage and model (used by the web page) |
| `POST /ingest` | Rebuilds the index. You can upload a PDF (`multipart/form-data`, field `file`). Invalid files are rejected, and the old index is kept |
| `GET /health` | Index status, chunk/table/figure counts, LLM configuration |

### Error handling

| Situation | Response |
|---|---|
| Empty or whitespace question, missing field, non-string, > 1000 characters, invalid JSON | `422`, with a readable message |
| PDF missing, damaged, password-protected or without text | The server still starts, `/health` explains the problem, `/ask` → `503` |
| Gemini daily free quota used up, or model unavailable | **Automatic fallback** to the next model in `GEMINI_FALLBACK_MODELS` |
| Gemini per-minute rate limit or 5xx | Waits for the delay Gemini asks for, then retries (up to 3×) |
| Every model fails (no key, all quotas used, timeout) | `502`, with a plain-English reason |
| Calculator called with bad arguments | The error is returned to the LLM, which corrects the call |
| Bad upload to `/ingest` | `400`. The new index is built in a temp folder, so the current index survives |
| Small talk ("hello", "thanks", "bye") | A fitting reply, with no LLM call and empty `sources` |

---

## 🧠 How it works

```mermaid
flowchart LR
    subgraph Ingestion["📥 Ingestion (once)"]
        A[PDF] --> B[PyMuPDF extraction<br/>text · tables · figures · formulas]
        B --> C[Chunker<br/>atomic tables/figures/formulas<br/>~900-char text chunks]
        C --> D[(FAISS<br/>bge-small embeddings)]
        C --> E[(BM25<br/>keyword index)]
    end
    subgraph Query["💬 Question → answer"]
        Q[POST /ask] --> V[Validation]
        V --> S[Hybrid search<br/>RRF fusion · top 8]
        D --> S
        E --> S
        S --> G{Relevance gate<br/>similarity ≥ 0.50?}
        G -- no --> IDK["I don't know"]
        G -- yes --> L[Gemini<br/>+ function calling]
        L <--> T[Python calculators<br/>book formulas]
        L --> R[Answer + cited sources]
    end
```

The full text diagrams and a code map are in **[ARCHITECTURE.md](ARCHITECTURE.md)**.

### Tech stack

| Component | Choice | Why |
|---|---|---|
| PDF parsing | **[PyMuPDF](https://pymupdf.readthedocs.io/)** | Text with fonts and positions, vector drawings, table detection and page rendering in one fast library |
| Embeddings | **[BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5)** (local) | Free, runs offline on a CPU, strong retrieval for its size. No API quota is spent on embeddings |
| Vector store | **[FAISS](https://github.com/facebookresearch/faiss)** `IndexFlatIP` | 219 chunks need exact search: under 1 ms, no tuning |
| Keyword search | **BM25** ([rank-bm25](https://github.com/dorianbrown/rank_bm25)) | Catches exact terms that embeddings blur: "lasso", "0.45", "Table A.1.1" |
| LLM | **[Google Gemini](https://ai.google.dev/)** `gemini-3.5-flash`, temperature 0 | Free tier, fast, reliable function calling. Automatic fallback to `gemini-3.5-flash-lite` |
| API | **[FastAPI](https://fastapi.tiangolo.com/)** + Pydantic | Input validation and automatic OpenAPI docs |

---

## 🎯 Design decisions

<details open>
<summary><b>📊 Tables: rows and columns kept together</b></summary>

<br>

PyMuPDF's `find_tables()` locates the grid under each *"Table X.Y.Z."* caption. The raw
grid is messy: wrapped lines become separate rows ("Linear / logistic re-" / "gression"),
and headers split across columns. `clean_table()` repairs it with four rules:

1. Merged cells (`None`) take the value of the cell to their left.
2. A cell with stacked values becomes several rows (the confusion matrix).
3. A column holding only one word is a broken header and is merged into its neighbour.
4. A row whose first cell is empty, or which follows a hyphen, continues the row above.

A hyphen is removed only if the joined word appears elsewhere in the book, so
"high-dimensional" keeps its hyphen while "re-gression" becomes "regression".

Each table chunk contains the caption, a Markdown table and **one sentence per row**, for
example *"Kernel SVM: Interpretability = low; Scales to big data = slow; …"*. Those row
sentences are what make a question like "which algorithms are slow to scale?" findable and
easy for the LLM to read. All 15 tables are checked cell by cell in the tests.
</details>

<details open>
<summary><b>🖼️ Figures: made searchable</b></summary>

<br>

The 18 figures are vector drawings. For each *"Figure X.Y.Z."* caption:

- **Region:** everything drawn between the caption and the body text above it. It is
  rendered to `data/figures/Figure_X.Y.Z.png`, and the web page shows it next to the answer.
- **Words inside the figure:** tree nodes, legends, `AUC=0.95`, `ŷ = 1.91x + 3.43` (bare
  axis ticks are dropped).
- **A stored description** (`data/figure_descriptions.json`): it spells out what only the
  picture shows. The decision tree is written as explicit rules (*"income above 40k AND debt
  ratio above 0.45 → Reject"*), and the early-stopping epoch (~76) is read off the loss
  curves.

Caption, description and inside-words form one figure chunk, indexed like any other text.
The descriptions were written with a vision model and checked by hand.
[`scripts/describe_figures.py`](scripts/describe_figures.py) can regenerate them with
Gemini vision.
</details>

<details open>
<summary><b>✂️ Chunking: about 900 characters, with nothing important ever cut</b></summary>

<br>

- **Atomic units:** a table, figure, numbered formula, definition box or worked example is
  always exactly **one** chunk, whatever its size. Shaded boxes are detected from the
  PDF's filled rectangles. A display formula is attached to the sentence that introduces it.
- **Merged paragraphs:** neighbouring paragraphs of the *same section* are merged up to
  **~900 characters (~200 tokens)**, which is 2–3 of the book's dense definitions. That is
  enough context for the LLM while keeping each chunk on one topic, so page citations stay
  precise. Larger chunks (2–3k characters) mixed unrelated definitions and blurred both the
  embeddings and the citations.
- **Context headers:** each chunk is embedded with a `section | label` header, so it can be
  found by its topic even when the paragraph never repeats the topic word.
- **Result:** 219 chunks (182 text, 15 tables, 18 figures, 4 formulas).
</details>

<details open>
<summary><b>🔍 Hybrid search</b></summary>

<br>

FAISS (cosine similarity) and BM25 each return their top 30 chunks. The two rankings are
merged with **Reciprocal Rank Fusion**, which needs no score calibration, and the top 8
chunks go to the LLM. If a question names an item ("Table 3.5.1", "Figure 7.1.1"), that
item is always included.
</details>

<details open>
<summary><b>🧮 Maths: done in Python, not by the LLM</b></summary>

<br>

[`app/calc/formulas.py`](app/calc/formulas.py) turns the book's formulas and fitted models
into tools that Gemini can call:

| Tool | Book reference |
|---|---|
| House-price model | §3.2, p.16 |
| Linear prediction · sigmoid · logistic probability | Eq. 3.1.1 · Eq. 4.1.1 |
| Bayes' theorem with counts (medical-test style) | Eq. 2.2.1 |
| Gradient-descent step | Eq. 2.3.1 |
| Precision / recall / F1 / accuracy / specificity | Table 5.3.2 |
| Softmax · odds multiplier · network parameter count | §4.3 · §4.2 · Figure 8.1.1 |
| MSE / RMSE / MAE · entropy / Gini | §3.6 · Figure 7.1.2 |
| Safe arithmetic evaluator (an AST whitelist, never `eval`) | anything else |

The LLM only **chooses the tool and copies the numbers**. Python computes the result and
writes the working, which is appended **word for word** to the answer, and the formula's
page is added to the sources. Every calculator is tested against the numbers printed in
the book.
</details>

<details open>
<summary><b>🚫 "I don't know" and false premises</b></summary>

<br>

1. **Relevance gate (no LLM call):** if the best chunk's cosine similarity is below
   **0.50**, the reply is *"I don't know. The book does not cover this."* Questions about the
   book score 0.6–0.85, while off-topic ones (e.g. "capital of France") score about 0.43.
2. **Grounding rules in the prompt:**
   - use only the excerpts, never general knowledge;
   - reply "I don't know" when the answer is missing;
   - for a false premise, start with **"No"** and name the correct alternative ("only lasso
     does").

   An "I don't know" answer always returns empty `sources`.
</details>

### ✨ Extra features

- 💬 **Web chat page** with conversation history
- 🖼️ The **matching table or figure is shown next to the answer**
- ⏱️ **Speed and token tracking** for every answer
- 🔁 **Automatic model fallback** for Gemini free-tier quotas
- 🐳 **Docker** support

---

## 🧪 Testing & evaluation

```powershell
python -m pytest              # 64 automated tests: no API key needed (the LLM is faked)
python -m eval.run_eval       # 34 graded questions with real Gemini calls → eval/results.md
python -m app.ingest.extract  # extraction report: data/processed/extraction_report.md
```

| Suite | Result |
|---|---|
| **Automated tests** (extraction, chunking, search, calculators, LLM client, pipeline, API) | ✅ **64 / 64 passing** |
| **Evaluation:** 7 text · 7 table · 7 figure · 7 calculation · 6 not-in-book | ✅ **34 / 34** on the final run |
| Median latency | **~1.7 s** per question |

Each evaluation iteration, the mistakes found and how they were fixed are documented in
**[TEST_REPORT.md](TEST_REPORT.md)**.

---

## ⚠️ Known limitations

- **Figure facts depend on the stored descriptions.** A different PDF would need
  `scripts/describe_figures.py`, and vision models can misread small numbers on plots.
- **Values read from plots are approximate.** For example, "early stopping at about epoch
  76" is read off a drawing, not a printed number.
- **The extraction rules are tuned to this book's layout** (heading font sizes, shaded
  boxes, caption positions). Two-column or scanned PDFs would need changes. There is no OCR,
  so scanned PDFs are rejected with a clear message.
- **The relevance gate uses a fixed threshold (0.50).** A badly worded but valid question
  could be refused. In testing, no valid question scored below 0.55.
- **Grounding relies on the LLM following the prompt** for topics the book only mentions
  (e.g. "who invented the transformer?"). It worked in every test, but this is not
  guaranteed.
- **Reasoning across many sections** works only if every needed chunk is in the top 8.
- **Free-tier quotas:** a free Gemini key allows about **20 requests per day** on
  `gemini-3.5-flash`. After that the app falls back to `gemini-3.5-flash-lite`, which is a
  little weaker. Per-minute limits can occasionally slow an answer to 15–20 s.
- `/ingest` with a different PDF replaces the knowledge base only until the next restart.

---

## 📂 Project structure

```
ml-essentials-pdf-chatbot/
├── app/
│   ├── api/          # FastAPI endpoints, error handlers, request/response schemas
│   ├── ingest/       # PDF extraction, chunking, index building
│   ├── retrieval/    # embeddings, FAISS + BM25 hybrid search
│   ├── calc/         # the book's formulas as Python tools
│   ├── llm/          # Gemini client: retries, model fallback, function calling
│   ├── qa/           # question-answering pipeline and prompts
│   └── web/          # chat web page
├── data/
│   ├── pdf/                      # Machine_Learning_Essentials.pdf
│   ├── figure_descriptions.json  # checked figure descriptions
│   └── figures/                  # rendered figure images
├── eval/             # 34 evaluation questions, runner, results
├── scripts/          # optional: regenerate figure descriptions with Gemini vision
├── tests/            # pytest suite (64 tests)
├── Dockerfile · docker-compose.yml
├── .env.example
└── requirements.txt
```

---

<div align="center">

Built with **Python** · **FastAPI** · **PyMuPDF** · **FAISS** · **Google Gemini**

<sub>Submission for the NidusLab AI Software Engineer Intern assessment</sub>

</div>
