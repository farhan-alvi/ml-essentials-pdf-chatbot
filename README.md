# Machine Learning Essentials: a PDF chatbot that actually reads the book

A Python + FastAPI chatbot that answers questions using **only** the 48-page book
*Machine_Learning_Essentials.pdf*. It can read text, tables, figures and formulas. It
does the maths in Python, cites the section, page and table/figure it used, and says
**"I don't know"** when the book has no answer.

It was built for the NidusLab AI Software Engineer Intern task. Mr. X's chatbot failed
four questions. This one answers all four correctly:

| Problem | Question | This chatbot answers | Source returned |
|---|---|---|---|
| Tables | Which algorithms are slow to scale to big data? | k-nearest neighbours and kernel SVM | Table A.1.1, p.47 |
| Figures | Loan tree: income above 40k, debt ratio 0.5. Approve? | No, reject (0.5 > 0.45) | Figure 7.1.1, p.33 |
| Maths | House-price model: 70 m², 5 years old. Price? | $179,500 = 40 + 2.1 × 70 − 1.5 × 5 (computed in Python) | 3.2, p.16 |
| Making things up | Does ridge regression set weights to exactly zero? | No, only lasso does | 3.5 p.17 + Table 3.5.1, p.18 |

Results on all 34 test questions (34/34 on the final run) are in [TEST_REPORT.md](TEST_REPORT.md). How it works is in
[ARCHITECTURE.md](ARCHITECTURE.md). How AI was used is in [AI_USAGE.md](AI_USAGE.md).

---

## 1. How to run it

### Requirements
* Python 3.11 or 3.12
* A free Gemini API key: <https://aistudio.google.com/apikey>
* About 1.5 GB of disk space (PyTorch is pulled in by sentence-transformers). The first
  run downloads the 130 MB embedding model.

### Setup (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env        # then open .env and paste your GEMINI_API_KEY
```
(macOS / Linux: `source .venv/bin/activate` and `cp .env.example .env`.)

### Start the API
```powershell
uvicorn app.api.main:app --port 8000
```
The first start builds the index, which takes about 30-60 s. Later starts load it in a
few seconds. You can also build it yourself with `python -m app.ingest.build_index`.

* Web chat page: <http://localhost:8000>
* Interactive API docs: <http://localhost:8000/docs>

### Ask a question (exact format from the task)
```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/ask -ContentType "application/json" `
  -Body '{"question": "Loan tree: income above 40k, debt ratio 0.5. Approve?"}'
```
```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Which algorithms are slow to scale to big data?"}'
```
```json
{"answer": "According to Table A.1.1, the algorithms that are slow to scale to big data are k-nearest neighbours and Kernel SVM.",
 "sources": [{"section": "A.1 Algorithm Selection Guide", "page": 47, "type": "table", "label": "Table A.1.1"}]}
```
`page` is the PDF page (1-48), and `type` is `text`, `table`, `figure` or `formula`. `label`
is the table/figure number, or the equation number for a formula. If the book has no
answer, the answer starts with "I don't know" and `sources` is `[]`.

### Other endpoints
| Endpoint | What it does |
|---|---|
| `POST /ask/detailed` | Same answer, plus the retrieved chunks, calculator calls, timing and token counts (used by the web page) |
| `POST /ingest` | Rebuild the index. Optionally upload a PDF (`multipart/form-data`, field `file`). Non-PDF, empty or damaged files get a 400 error, and the old index is kept. |
| `GET /health` | Shows whether the index is loaded and the LLM configured, with index statistics |

### Tests and evaluation
```powershell
python -m pytest              # 56 tests, no API key needed (the LLM is faked)
python -m eval.run_eval       # 34 graded questions with real Gemini calls -> eval/results.md
python -m app.ingest.extract  # writes data/processed/extraction_report.md (everything extracted, for checking by eye)
```

### Docker (optional)
```powershell
docker compose up --build     # reads your key from .env, serves on http://localhost:8000
```

---

## 2. What I used

| Part | Choice | Why |
|---|---|---|
| PDF reading | **PyMuPDF** (`pymupdf`) | Text with font sizes and positions, vector drawings, table detection and page rendering in one fast library |
| Embeddings | **BAAI/bge-small-en-v1.5** (sentence-transformers, local) | Free, runs offline on a CPU and does well on retrieval benchmarks for its size. No API quota is spent on embeddings |
| Vector store | **FAISS** `IndexFlatIP` | 219 chunks is tiny, so exact search takes under 1 ms and needs no tuning |
| Keyword search | **BM25** (`rank-bm25`) | Catches exact words that embeddings blur: "lasso", "0.45", "Table A.1.1" |
| LLM | **Gemini `gemini-3.5-flash`** (free tier), temperature 0, with automatic fallback to `gemini-3.5-flash-lite` and others | Free, fast, supports function calling. Changeable with `GEMINI_MODEL` / `GEMINI_FALLBACK_MODELS` |
| Figure descriptions | Saved in `data/figure_descriptions.json`, written with a vision model (Claude) and checked by hand | The tool runs without any vision model. `scripts/describe_figures.py` regenerates them with Gemini vision |
| API | **FastAPI** + pydantic | Input validation, automatic docs |

---

## 3. Main choices

### Tables: keep rows and columns together
PyMuPDF's `find_tables()` finds the grid under each "Table X.Y.Z." caption. The raw grid is
messy: every wrapped line becomes its own row ("Linear / logistic re-" / "gression"), and
two-line headers are split ("Scales" + "to" + "big data"). `clean_table()` repairs that with
four simple rules:
1. Merged cells (`None`) copy the cell to their left.
2. A cell with stacked values becomes several rows (the confusion matrix).
3. A column with only one word in it is a broken header and is joined to its neighbour.
4. A row whose first cell is empty, or follows a hyphen, continues the row above.

Hyphens are removed only when the joined word exists elsewhere in the book, so
"high-dimensional" keeps its hyphen while "re-gression" becomes "regression".

Each table chunk contains the caption, a Markdown table, and **one sentence per row**
("Kernel SVM: Interpretability = low; Scales to big data = slow; ..."). The row sentences
are what make "which algorithms are slow to scale?" findable by embeddings, and easy for
the LLM to read. All 15 tables are checked cell by cell in `tests/test_extraction.py`.

### Figures: make them searchable
The 18 figures are vector drawings. For each "Figure X.Y.Z." caption:
* **Area:** everything drawn between the caption and the nearest body text above it. It is
  rendered to `data/figures/Figure_X.Y.Z.png`, which the web page shows next to the answer.
* **Words drawn inside the figure** are extracted (tree nodes, legends, "AUC=0.95",
  "ŷ = 1.91x + 3.43"). Bare axis tick numbers are dropped.
* **A stored description** from `data/figure_descriptions.json` is added. Each description
  spells out what only the picture shows. For the decision tree, every branch is written as
  a rule: "income above 40k and debt ratio above 0.45 → Reject". For the loss curves, the
  early-stopping epoch (~76) is stated.

Caption + description + inside-words form one figure chunk, embedded and keyword-indexed
like any text. A figure's section comes from its number. LaTeX sometimes floats a figure
onto the next section's page (Figure 3.4.1 is printed under section 3.5).

### Chunking (why ~900 characters)
The book is very dense: almost every paragraph is one definition of 200-450 characters.
* **Never cut:** a table, a figure, a numbered formula, a definition box or a worked example
  is always exactly one chunk, whatever its size. Shaded boxes are detected from the PDF's
  filled rectangles, and a display formula is glued to the sentence that introduces it.
  Tests check that each of these appears in exactly one chunk.
* **Merge small paragraphs:** neighbouring paragraphs of the *same section* are merged up to
  ~900 characters (~200 tokens). That is 2-3 definitions: enough context for the LLM, small
  enough that each chunk is about one topic. Page and section citations stay precise, and 8
  chunks fit easily in the prompt. Bigger chunks (2-3k characters) mixed unrelated
  definitions, which blurred the embeddings and the citations.
* Every chunk is embedded with a header line `section | label`, so a paragraph that never
  repeats its topic word can still be found by it.
* Result: 219 chunks (182 text, 15 tables, 18 figures, 4 formulas).

### Search
FAISS (cosine) and BM25 each return their top 30. The two rankings are merged with
**Reciprocal Rank Fusion**, which needs no score calibration, and the top 8 chunks go to
the LLM. A question that names "Table 3.5.1" or "Figure 7.1.1" always gets that item.

### Maths: Python, not the LLM
`app/calc/formulas.py` turns the book's formulas and fitted models into Python functions:
* the house-price model (p.16)
* linear prediction (Eq. 3.1.1), sigmoid (Eq. 4.1.1) and logistic probability
* Bayes with counts like the medical-test example (Eq. 2.2.1)
* a gradient-descent step (Eq. 2.3.1)
* precision / recall / F1 / accuracy / specificity (Table 5.3.2)
* softmax, odds multiplier, network parameter count (Figure 8.1.1), MSE/RMSE/MAE, entropy/Gini
* a safe arithmetic evaluator (an AST whitelist, never `eval`) for anything else

Gemini is given these as **function-calling tools**. The LLM only picks the tool and copies
the numbers from the question. Python computes the result and writes the step-by-step
working, which is appended **word for word** to the answer. The formula's page is added to
the sources. Every calculator is tested against the numbers printed in the book (220k,
16%, 99.4%/67%/80%/73%, 66/24/10%, 46 parameters...).

### "I don't know" and false premises
Two layers:
1. **Relevance gate (no LLM call).** If the best chunk's cosine similarity is below
   **0.50**, the answer is "I don't know. The book does not cover this." Questions about the
   book score 0.6-0.85; off-topic ones ("capital of France") score ~0.43.
2. **Prompt rules.** Answer only from the excerpts, never from general knowledge. Start with
   "I don't know" if the answer is missing. If the question has a false premise, say "No"
   and give what the book says, including the right alternative ("only lasso does"). The
   pipeline returns empty `sources` for any "I don't know" answer.

### Error handling
| Problem | Response |
|---|---|
| Empty or whitespace question, missing field, not a string, over 1000 characters, invalid JSON | `422` with a readable message |
| Missing, damaged, password-protected or text-less PDF | The API still starts, `/health` explains, `/ask` returns `503` |
| Gemini daily free quota used up, or model unavailable | Switches automatically to the next model in `GEMINI_FALLBACK_MODELS` |
| Gemini per-minute limit or 5xx | Waits the delay Gemini asks for and retries (3 times) |
| Gemini fails on every model (no key, all quotas used, timeout, blocked answer) | `502` with a plain-English reason |
| A greeting ("hello", "thanks") | A short explanation of what the bot does, no LLM call, empty `sources` |
| A calculator gets bad arguments | The error goes back to the LLM, which corrects the call |
| `/ingest` with a bad file | `400`; the new index is built in a temp folder, so the old index survives |

### Bonus features
A web chat page (with history) that shows the matching **table or figure next to the
answer**, the calculator calls and the retrieved chunks. It also shows **speed and token
tracking** for each answer, and there is **Docker** support.

---

## 4. What does not work well yet

* **Figure facts depend on the stored descriptions.** They were written with a vision model
  and checked by hand. A different PDF would need `scripts/describe_figures.py`, and vision
  models sometimes misread small numbers on plots. Without descriptions, only the caption
  and the words inside the figure are searchable.
* **Readings from plots are approximate.** "Early stopping at about epoch 76" or "peak
  about 0.57" are read off a drawing, not printed numbers.
* **Extraction rules are tuned to this book's LaTeX layout** (font sizes for headings, shaded
  boxes, captions). Another PDF with a different layout, two columns or scanned pages would
  need adjustments. Scanned PDFs are rejected with a clear message (no OCR).
* **The relevance gate is a fixed threshold (0.50).** A badly worded but valid question could
  be refused. On the 34 test questions no valid question fell below 0.55.
* **Questions the book only touches on** (e.g. "who invented the transformer?") rely on the
  LLM obeying the prompt. Gemini did in all test cases, but it is not guaranteed.
* **Multi-step reasoning across many sections** (e.g. comparing four algorithms on three
  tables) works only if all the needed chunks are in the top 8.
* **Free-tier limits.** A free Gemini key allows only about **20 requests per day for
  `gemini-3.5-flash`** (a calculation question uses 2). After that the app switches to
  `gemini-3.5-flash-lite`, which is weaker: it needed extra prompt reminders to name the
  correct alternative in false-premise answers (see TEST_REPORT.md). The per-minute limits
  can also make one answer take 15-20 s. When every model's quota is used up, `/ask`
  returns `502` with a message saying so, until the quota resets (midnight Pacific time).
* `/ingest` with a different PDF replaces the knowledge base until the next restart. At
  startup the configured book is always used.

---

## 5. Project layout
```
app/
  api/        main.py (endpoints, errors), schemas.py (request/response models)
  ingest/     extract.py (PDF → elements), chunker.py, build_index.py
  retrieval/  index.py (embeddings, FAISS, BM25, fusion)
  calc/       formulas.py (book formulas as tools)
  llm/        client.py (Gemini, retries, function calling)
  qa/         pipeline.py, prompts.py
  web/        index.html (chat page)
data/
  pdf/Machine_Learning_Essentials.pdf
  figure_descriptions.json   (stored figure descriptions, so no vision model is needed)
  figures/                   (rendered figure PNGs)
eval/         questions.json, run_eval.py, results.md, results.json
scripts/      describe_figures.py (optional Gemini vision)
tests/        pytest suite
```
