# Evaluation results

Model: `gemini-3.5-flash` · embeddings: `BAAI/bge-small-en-v1.5` · run: 2026-12-10 20:03

**Overall: 1 / 1 correct (100%)**

| Category | Correct |
|---|---|
| calculation | 1 / 1 |

## calculation

| ID | Question | Expected | Got | Sources | Result |
|---|---|---|---|---|---|
| C4 | The fraud model's threshold is lowered and it now flags 300 transactions, 95 of them fraudulent. What are its precision and recall? | Precision = 95/300 = 31.7%; recall = 95/100 = 95% (there are 100 frauds). | Precision is 31.7% and recall is 95.0%. | text p.28; text p.26 | ✅ |
