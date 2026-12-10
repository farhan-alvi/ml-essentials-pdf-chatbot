# Architecture

Two flows: **building the index** (once, from the PDF) and **answering a question** (every request).

## 1. How the PDF becomes chunks

```
Machine_Learning_Essentials.pdf (48 pages)
        │
        ▼  app/ingest/extract.py  (PyMuPDF only)
┌───────────────────────────────────────────────────────────────────────────────┐
│ For every page:                                                               │
│  • drop page furniture (running head, page number) and the table of contents  │
│  • headings by font size  → current section ("7.1 Decision Trees")            │
│  • "Table X.Y.Z." caption → find_tables() grid below it → clean_table():      │
│        merge wrapped rows, split stacked rows, rejoin hyphenated words        │
│  • "Figure X.Y.Z." caption → figure area = drawings above the caption         │
│        → render PNG (data/figures) + words drawn inside + stored description  │
│  • shaded boxes (definitions, worked examples, key ideas) → one unit each     │
│  • numbered equation "(4.1.1)" → fraction bars rebuilt: (1) / (1 + e^(−z))    │
│  • paragraph that continues on the next page → joined to its start            │
└───────────────────────────────────────────────────────────────────────────────┘
        │  320 elements: text · formula · table (15) · figure (18)
        │  each with page, section, label   → data/processed/extraction_report.md
        ▼  app/ingest/chunker.py
┌───────────────────────────────────────────────────────────────────────────────┐
│ table / figure / formula / definition / worked example → ONE chunk, never cut │
│ ordinary paragraphs of one section → merged up to ~900 characters             │
│ exercises of a chapter → one chunk                                            │
└───────────────────────────────────────────────────────────────────────────────┘
        │  219 chunks
        ▼  app/retrieval/index.py
   "section | label" header + chunk text
        ├──► bge-small-en-v1.5 embeddings ──► FAISS IndexFlatIP   (meaning)
        └──► tokens ─────────────────────► BM25                 (exact words)
        saved to data/index/ (rebuilt automatically when the PDF or descriptions change)
```

## 2. How a question becomes an answer

```
POST /ask {"question": "..."}
        │
        ▼  validation (pydantic): not empty, a string, ≤ 1000 characters   → 422 otherwise
        ▼  hybrid search: FAISS top-30 + BM25 top-30 → Reciprocal Rank Fusion → top 8
        │     (a question naming "Table 3.5.1" / "Figure 7.1.1" always gets that item)
        ▼  relevance gate: best cosine similarity < 0.50 → "I don't know", no LLM call
        ▼  Gemini (temperature 0) gets the 8 chunks as [S1]..[S8] with type/section/page/label
        │     rules: only use the excerpts · "I don't know" if missing · correct false premises
        │            · cite [S#] · never do arithmetic, call a tool instead
        │
        ├── needs maths? ──► function call, e.g. house_price_model(area_m2=70, age_years=5)
        │                    app/calc/formulas.py computes in Python with the book's formula
        │                    and writes the working  → result goes back to Gemini
        ▼
   final text ──► [S#] tags → sources (section, page, type, label)
              ──► "I don't know..." → sources = []
              ──► calculation working appended word for word (+ the formula as a source)
        │
        ▼
{"answer": "...", "sources": [{"section": "7.1 Decision Trees", "page": 33,
                               "type": "figure", "label": "Figure 7.1.1"}]}
```

Errors: unreadable/missing PDF → the API still starts and `/ask` returns 503 with the reason;
Gemini daily free quota used up → automatic switch to the next model in GEMINI_FALLBACK_MODELS;
per-minute limit → wait and retry; every model failing → 502 with a plain reason;
greetings ("hello") → short help text, no LLM call, no sources;
bad upload to `/ingest` → 400, and the old index is kept (new index built in a temp folder).

## Code map

| File | Role |
|---|---|
| `app/ingest/extract.py` | PDF → elements (text, tables, figures, formulas) |
| `app/ingest/chunker.py` | elements → chunks |
| `app/ingest/build_index.py` | extract + chunk + embed + save; freshness check |
| `app/retrieval/index.py` | embedder, FAISS + BM25 hybrid search |
| `app/calc/formulas.py` | the book's formulas as Python tools (+ JSON schemas) |
| `app/llm/client.py` | Gemini client (retries, function calling), `LLMError` |
| `app/qa/prompts.py`, `app/qa/pipeline.py` | prompt, tool loop, sources, "I don't know" |
| `app/api/main.py`, `app/api/schemas.py` | FastAPI endpoints and error handling |
| `app/web/index.html` | chat page (shows the matching table / figure) |
| `eval/` | 34 graded questions and the evaluation runner |
| `tests/` | 56 pytest tests (no API key needed) |
