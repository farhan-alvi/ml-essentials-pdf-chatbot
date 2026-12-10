# Test report

## Summary

| | Result |
|---|---|
| Evaluation questions | **34** (7 text, 7 table, 7 figure, 7 calculation, 6 not-in-book; 3 have a false premise) |
| Final score | **34 / 34 (100%)** on the final run, 2026-12-10, answered by `gemini-3.5-flash-lite` (see note) |
| Earlier runs | 12/34 → 33/34 → 34/34 → 33/34 (+ grader fix) → 34/34. The mistakes behind each are described below |
| Mr. X's 4 questions | All correct, with the expected table/figure/page |
| Automated tests (`pytest`) | **56 passed**, no API key needed |
| Speed | Median **1.7 s** per question. Slowest 21 s, when Gemini's per-minute limit made the client wait and retry |
| Cost | Free tier. About 4,000 tokens per question (the 8 excerpts are most of it) |

**Note on the model:** the main model is `gemini-3.5-flash`. On a free key it allows only
**20 requests per day**, and those were used up during the first evaluation run (mistake 1
below). The final runs were therefore answered by the first fallback model,
`gemini-3.5-flash-lite`. That is a weaker model, so the score is a fair test of the pipeline
rather than of a strong LLM.

**Honest limits of this score:**
* I wrote the questions after reading the book, and some prompt rules were improved while
  looking at the failures of these same questions. A score on new, unseen questions would
  probably be a bit lower.
* Grading is automatic: an answer is correct when it contains the key words and cites an
  expected page (`eval/questions.json` says exactly what is checked). I also read every
  answer by hand. The answers are summarised below, and the full text is in
  `eval/results.json` / `eval/results.md`.

How to reproduce:
```powershell
python -m pytest            # unit + API tests (fake LLM)
python -m eval.run_eval     # 34 questions, real Gemini calls -> eval/results.md
```

## Results by question (final run)

| ID | Type | Question (short) | Answer given (short) | Sources returned | OK |
|---|---|---|---|---|---|
| T1 | text | Parameter vs hyperparameter | Parameter learned from the training data; hyperparameter chosen by the practitioner before training | p.8 | ✅ |
| T2 | text | Data leakage, classic example | Information unavailable at prediction time leaks into training; scaling on the full dataset before splitting | p.24 | ✅ |
| T3 | text | What does k-means++ do | Spreads the starting centroids apart, less risk of a bad local optimum | p.43 | ✅ |
| T4 | text | Medical test: fraction of true positives | 95 of 590, about 16% | p.11 | ✅ |
| T5 | text | Why Naïve Bayes is overconfident | Treats correlated clues as independent evidence | p.31 | ✅ |
| T6 | text, false premise | "Neural networks have convex objectives..." | **No**, they don't; linear/logistic regression and SVMs do | p.12 | ✅ |
| T7 | text | Dropout at training vs prediction | Switches off random units in training; all units used for predictions | p.41 | ✅ |
| B1 | table | **Slow to scale to big data?** | k-nearest neighbours and kernel SVM | **Table A.1.1 p.47** | ✅ |
| B2 | table, false premise | **Ridge sets weights to exactly zero?** | **No**; lasso is the one that does | **Table 3.5.1 p.18** | ✅ |
| B3 | table | Activation with range −1 to 1 | tanh | Table 8.2.1 p.40, Figure 8.2.1 p.39 | ✅ |
| B4 | table | Bagging vs boosting reduce what | Bagging variance, boosting bias | Table 7.2.1 p.35 | ✅ |
| B5 | table | Price of the 150 m² house | $360,000 | Table 1.2.1 p.6 | ✅ (see weak spots) |
| B6 | table | Distance for binary/categorical data | Hamming | Table 6.1.1 p.30 | ✅ |
| B7 | table, false premise | "Lasso has a direct formula like ridge..." | **No**, only OLS and ridge have one | Table 3.5.1 p.18 | ✅ |
| F1 | figure | **Loan tree: >40k, debt ratio 0.5** | **Not approved: reject** (0.5 is above 0.45) | **Figure 7.1.1 p.33** | ✅ |
| F2 | figure | Loan tree: ≤40k with guarantor | Approved | Figure 7.1.1 p.33 | ✅ |
| F3 | figure | ROC: higher AUC | k-NN (k=15), 0.95 | Figure 5.3.1 p.27 | ✅ |
| F4 | figure | Early-stopping epoch | About epoch 76 (only shown in the plot) | Figure 5.5.1 p.27 | ✅ |
| F5 | figure | Fitted line equation | ŷ = 1.91x + 3.43 (only printed inside the plot) | Figure 3.2.1 p.16 | ✅ |
| F6 | figure | Test error vs complexity | U-shaped, minimum at the sweet spot | Figure 3.4.1 p.18 | ✅ |
| F7 | figure | Units per hidden layer, outputs | 4 per hidden layer, 2 outputs | Figure 8.1.1 p.39 | ✅ |
| C1 | calc | **70 m², 5 years** | **$179,500** + Python working 40 + 2.1×70 − 1.5×5 | p.16 | ✅ |
| C2 | calc | 120 m², 4 years | $286,000 | p.16 | ✅ |
| C3 | calc | Medical test with 10% prevalence | 67.9% (950 / 1400) | p.11, Equation (2.2.1) | ✅ |
| C4 | calc | Fraud exercise: 300 flagged, 95 fraud | Precision 31.7%, recall 95.0% (uses the 100 frauds from the worked example) | p.28, p.26 | ✅ |
| C5 | calc | Parameters of a 4-5-3 network | 43 | Figure 8.1.1 p.39 | ✅ |
| C6 | calc | Odds factor for weight 0.7 | About 2 (e^0.7 = 2.01 in the working) | p.21, p.23 | ✅ |
| C7 | calc | sigmoid(2) | 0.8808 | Equation (4.1.1) p.20 | ✅ |
| N1 | not in book | Capital of France | I don't know (refused by the relevance gate, no LLM call) | none | ✅ |
| N2 | not in book | Who invented the transformer | I don't know | none | ✅ |
| N3 | not in book | XGBoost missing values | I don't know | none | ✅ |
| N4 | not in book | Adam default learning rate | I don't know | none | ✅ |
| N5 | not in book | ResNet-50 layers | I don't know | none | ✅ |
| N6 | not in book | BLEU score | I don't know | none | ✅ |

N2-N6 are deliberately close to the book: the book mentions transformers, XGBoost, Adam and
residual connections, so those questions pass the relevance gate. The LLM itself had to
notice the specific fact is missing.

## Mistakes found, why they happened, and what I changed

Every one of these happened in a real run. Each fix was checked by running the question
again, several times for the flaky ones.

### 1. 22 of 34 answers failed with "429 RESOURCE_EXHAUSTED" (first run: 12/34)
* **What happened:** after 12 questions, every request failed, and the web page showed a
  long raw Gemini error.
* **Why:** the free tier for `gemini-3.5-flash` allows only **20 requests per day per model**
  (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, quota 20). A calculation question
  uses 2 requests (tool call + final answer). The old client treated this like a short rate
  limit and retried the same model, which can never succeed until the next day.
* **Fix (`app/llm/client.py`):**
  * The client now tells a *daily* quota apart from a *per-minute* limit.
  * On a daily quota (or a missing model) it switches at once to the next model in
    `GEMINI_FALLBACK_MODELS` and skips the exhausted model until its reset time.
  * On a per-minute limit it waits the delay Gemini asks for.
  * If every model fails, the error message says so in plain words.
  * Covered by `tests/test_llm_client.py`.

### 2. "Does ridge regression set weights to exactly zero?": correct "No", but "only lasso does" was left out (flaky)
* **Why:** after switching to the smaller `flash-lite` model, it answered the yes/no part
  correctly and cited Table 3.5.1, but often stopped there. A rule in the long system
  prompt was not enough for the smaller model (it passed 2 of 3 runs).
* **Fix:** the rule now says to always name the method that *does* have the property. A
  one-line reminder is also placed **right after the question** in the user prompt, because
  small models follow the most recent instruction best. Result: 3/3 runs mention lasso, and
  the other false-premise questions (T6, B7) and "I don't know" questions still pass.

### 3. Medical test at 10% prevalence: "about 67%" instead of 67.9%
* **Why:** Python computed 0.6786 correctly and showed "≈ 67.9%" in the working, but the LLM
  re-rounded the number when writing its sentence. The working and the answer disagreed.
* **Fix:** every calculator result now includes a `final_line` (the rounded result exactly
  as Python wrote it), and the prompt says to quote it without re-rounding. Now: "about
  67.9%".

### 4. Fraud exercise (300 flagged, 95 fraudulent): "I don't know"
* **Why:** recall needs the total number of frauds (100). That number is in the *worked
  example* on p.26, not in the exercise on p.28. Both chunks were retrieved (S1 and S2), but
  the model did not connect them and gave up.
* **Fix:** a prompt rule says that a question about an exercise, or a changed version of a
  worked example, should take the missing numbers from that example in the excerpts. Now it
  answers precision 31.7%, recall 95.0%.

### 5. A look-up question got a fake "calculation"
* **What happened:** for "Which algorithms are slow to scale to big data?", the lite model
  called the arithmetic tool with the expression `0`. The answer then ended with
  "Working: Find slow algorithms from Table A.1.1: 0 = 0".
* **Fix:** the prompt says a table look-up is not a calculation. The pipeline also ignores
  "calculations" that contain no arithmetic, and duplicate workings.

### 6. "Hello" was answered "Hello." with a citation to the Preface
* **Why:** "Hello" is similar enough to the friendly Preface to pass the relevance gate.
  The LLM replied without citing anything, so the "use the top result as source" fallback
  attached page 2.
* **Fix:** greetings and small talk ("hi", "thanks", "what can you do?") get a short
  explanation of what the bot does, with no LLM call and empty `sources`. Tested in
  `tests/test_pipeline_and_api.py`.

### 7. A grading mistake (my test, not the chatbot)
C4 was marked wrong in one run although the answer said "recall is 95.0%". The grader only
accepted "95%" or "0.95". `"95.0%"` was added to the accepted forms, and `--regrade` lets
saved answers be re-scored without new API calls. The same kind of mistake happened in the
unit tests: I expected 9 worked examples, but the book has 10.

## Weak spots still visible in the final answers
* **B5:** the price of the 150 m² house is right ($360,000, read from Table 1.2.1). But the
  lite model added an unneeded remark about the house-price model. It is correct but noisy.
* **C6:** "multiplies the odds by about 2". The exact 2.01 is only in the working.
* **C1** also cites an exercise page (p.19) next to the real source (p.16). Extra sources
  happen when the model cites more excerpts than it needs.
* **Latency spikes:** 16-21 s on four questions, caused by waiting for the per-minute rate
  limit. With `gemini-3.5-flash` (before its daily quota ran out) answers took 2-5 s.
* The final run used the lite fallback model. With the main model, answers were a little
  better worded, but it was only tested on about 20 questions before its quota ran out.

## Automated tests (`python -m pytest`: 56 passed)

| File | What it checks |
|---|---|
| `test_extraction.py` | All 15 tables and 18 figures found with the right number and page. Table A.1.1 and 3.5.1 checked cell by cell. The confusion matrix's stacked cells split correctly. The 4 equations come out as readable formulas. 10 worked examples kept whole. Missing, damaged and text-less PDFs give clear errors |
| `test_chunking_and_search.py` | Every table/figure/formula/worked example is in exactly one chunk. Search ranks the right item in the top 3 for Mr. X's questions. "Capital of France" scores under the gate |
| `test_calculators.py` | Every calculator reproduces the book's printed numbers (220k, 16%, 99.4/67/80/73%, 66/24/10%, 46 parameters...). Bad inputs return errors. The expression evaluator blocks code injection |
| `test_llm_client.py` | Model fallback on a daily quota, skipping missing models, a readable error when all fail, no retry on bad requests, missing key |
| `test_pipeline_and_api.py` | Exact `/ask` response format. 422 for empty/blank/missing/non-string/too-long/invalid-JSON questions. 502 on LLM failure, 503 without an index, 400 for bad uploads. Tool errors are sent back to the LLM. "I don't know" gives empty sources. Small talk |
