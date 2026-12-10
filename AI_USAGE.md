# How I used AI

## Tools I used

| Tool | What for |
|---|---|
| **Claude Code** (Anthropic, Claude Opus model, in the Claude desktop app) | My coding assistant. I used it to break down the task, design the pipeline with me, write most of the code, tests and first drafts of the documents, and run and debug the program. It also wrote the 18 figure descriptions from the rendered figure images, acting as the vision model |
| **Gemini `gemini-3.5-flash`** (Google AI Studio, free tier; `gemini-3.5-flash-lite` as fallback) | The LLM *inside* the chatbot. It reads the retrieved book excerpts and writes the answers. It was not used to write code |
| **BAAI/bge-small-en-v1.5** | A local embedding model used for search (a model, not an assistant) |

## Who did what

The project was a collaboration. The AI did most of the typing. I set the direction, made
the key decisions, reviewed the work, and tested and verified the result.

### What the AI mostly wrote
* **Most of the Python code:**
  * the PDF extraction (`app/ingest/extract.py`) and the chunker
  * the hybrid FAISS + BM25 search
  * the book-formula calculators
  * the Gemini client, the question-answering pipeline and the FastAPI app
  * the web page
* **The 64 pytest tests and the evaluation runner** (`eval/run_eval.py`), together with the
  first version of the 34 evaluation questions.
* **First drafts of the documents:** README, ARCHITECTURE, TEST_REPORT and this file. I reviewed these and asked for changes.

### What I did and decided myself
* **Understood the task first.** Before any code was written, I had the AI explain the
  assessment step by step. I checked that every requirement was covered, including the
  exact `/ask` format, the "I don't know" behaviour, the error handling and Mr. X's four
  questions.
* **Made the main decisions:**
  * I chose **Google Gemini** as the LLM instead of the AI's suggestion (see below).
  * I approved the overall design: hybrid search, calculations in Python, figures made
    searchable through descriptions.
  * I decided to install Python 3.12 for the project.
* **Controlled how the project was built.**
  * I asked for the work to be done in small milestones, and I staged and committed each
    milestone myself in VS Code with a clear message. The git history therefore shows the
    project growing step by step, from PDF extraction to search and calculators, then the
    API and web page, then fallback models, tests, evaluation and documentation.
  * I also set up the repository myself and learned to follow the commits in VS Code's
    graph view.
* **Reviewed the code.** I went through the project file by file, including extraction,
  chunking, search, calculators, the LLM client, the pipeline and the API, to understand
  how each part works and how they connect.
* **Kept the API key safe.** I created the Gemini API key and kept it only in `.env`, which
  is git-ignored. It was never pasted into the chat or committed.
* **Tested it as a real user and found real bugs.** I ran the server and asked questions in
  the web page, and checked the answers and the cited pages against the PDF. Two bugs were
  found through my testing:
  * **The quota failure.** The chatbot started returning long red `429 RESOURCE_EXHAUSTED`
    errors. I reported it with a screenshot. That led to the automatic model fallback and a
    readable error message.
  * **Wrong replies to small talk.** Messages like "okay" or "thank you" were answered with
    "I don't know. The book does not cover this.", which is technically "safe" but wrong for
    a user. I pointed out that the bot should reply naturally, which led to separate replies
    for thanks, greetings, "ok" and goodbye, while real questions still go to the book.
* **Insisted on verification.** I asked for the whole program to be tested again and again
  until nothing was broken, not just for code to be written. This produced the repeated
  evaluation runs in TEST_REPORT.md (12/34 → 33/34 → 34/34).
* **Edited the documentation.** I reviewed the README and the other documents so they
  describe the project accurately, and I rewrote parts of this file to state my own role
  clearly.

### How I made sure I understand it
I did not want a project I could only run but not explain, so I made sure I can explain
each design decision and its reason:

* **Why tables become one sentence per row.** A Markdown table alone embeds poorly. A row
  such as "Kernel SVM: Scales to big data = slow" is something both the search and the LLM
  can match directly to "which algorithms are slow to scale?".
* **Why calculations are done in Python.** An LLM can make arithmetic mistakes. Here Gemini
  only chooses a tool (for example `house_price_model`) and copies the numbers from the
  question. Python computes the result with the book's own formula and writes the working,
  which is attached to the answer word for word.
* **How "I don't know" works.** There are two layers:
  * a relevance gate: if the best match's similarity is below 0.50, the LLM is never called;
  * a prompt rule that makes the LLM refuse when the excerpts don't contain the answer.
  Off-topic questions score around 0.43, and real book questions score 0.6–0.85.
* **Why search is hybrid.** Embeddings understand meaning. BM25 catches exact words like
  "lasso", "0.45" or "Table A.1.1". Reciprocal Rank Fusion combines both rankings without
  needing to calibrate their scores.
* **Why chunks are about 900 characters, and why tables, figures, formulas and worked
  examples are never split.** That size keeps each chunk on one topic with precise page
  citations. Cutting a table or worked example in half would separate the numbers from
  their meaning.
* **How the model fallback works.** The client tells a daily quota apart from a per-minute
  limit, and only switches models for the daily one.

I can also follow a question through the code end to end: `/ask` → validation → hybrid
search → relevance gate → Gemini with tools → calculator → citations turned into `sources`.

## One AI idea I did not accept, and why

The AI recommended **Groq (Llama 3.3 70B)** as the LLM. I chose **Google Gemini** instead:
* it has a free API key through Google AI Studio;
* it has reliable function calling, which the calculators depend on;
* I preferred to work with Google's ecosystem.

Because the LLM sits behind a small interface (`app/llm/client.py`), the choice did not
change the rest of the design. That later paid off: switching between Gemini models for
the fallback needed changes in only one file.

## Mistakes the AI made, and how they were found

1. **It used an LLM model that no longer exists for new users.** The first default was
   `gemini-2.5-flash`. The first real request failed with `404 NOT_FOUND ... no longer
   available to new users`. We listed the models available to the key and switched to
   `gemini-3.5-flash`. This was found by running the pipeline end to end, not by reading
   code.
2. **It wrote a test answer into a figure description.** The first description of Figure
   7.1.1 included the example "income above 40k with a debt ratio of 0.5 is rejected". That
   is word for word one of the hiring team's test questions, so the figure test would have
   been meaningless. The sentence was removed. The description now only states the tree's
   four rules, and the chatbot has to apply them itself.
3. **It had bugs in the formula extraction that reading the code did not catch.**
   * A regular-expression back-reference (`\1`) was corrupted when the code was edited
     through a shell command.
   * `Rect.intersects()` in PyMuPDF ignores zero-height rectangles, and fraction bars have
     zero height.

   Both were found by printing what was extracted for the four numbered equations: the
   sigmoid came out as `sigmoid(z) = 1 1 + e−z`. Now it is
   `sigmoid(z) = (1) / (1 + e^(−z))`, and a test checks it.
4. **It used up the free daily quota and did not handle it.** The first full evaluation run
   sent about 50 requests, but a free key allows only 20 per day for `gemini-3.5-flash`.
   The client treated "daily quota used up" like a short rate limit and kept retrying the
   same model. I found this as a long `429 RESOURCE_EXHAUSTED` error in the web page and
   reported it. The client now reads which quota was hit and switches to fallback models,
   and the error message is readable.
5. **It did not think about normal conversation.** The first version treated every message
   as a book question, so "okay" or "thank you" got "I don't know". I found this while
   testing in the browser. It was fixed with fitting replies for small talk.
6. **It wrote a wrong expectation in a test.** The AI assumed the book has 9 worked
   examples. The test failed, and a recount showed there are 10. The test was wrong, not
   the code.

## What I learned from using it this way

* **AI speeds up coding, but correctness still needs a human check.** Several mistakes
  above (the removed model, the quota handling, the small-talk replies) looked fine in the
  code. They only showed up when I actually ran the program and used it like a real user.
  Testing the real product is not optional.
* **Look at the data, not just the final answers.** Most extraction problems were only
  visible in the extraction report: table rows split across lines, broken fractions,
  figures floating into the next section. I learned that in a RAG system the answer can
  only be as good as what was extracted and retrieved.
* **"Garbage in, garbage out" applies to retrieval.** Good chunking, keeping tables whole,
  and turning figures into searchable text mattered more than the choice of LLM.
* **LLMs should not do the maths.** Letting the model call a Python function and only
  explain the result removed a whole class of errors. This pattern (an LLM plus
  deterministic tools) is something I will reuse.
* **Production details matter as much as the "AI" part.** Free-tier quotas, rate limits,
  model deprecations, input validation and clear error messages decided whether the
  chatbot actually worked for a user. I learned to design for failure: fallbacks, retries
  and readable errors.
* **Measure, don't guess.** A fixed question set with expected answers made every change
  measurable (12/34 → 34/34). It also showed that a weaker model needs clearer
  instructions, and that even a grader can be wrong.
* **Being honest about limits makes a project stronger.** Writing down what still does not
  work well, and where the score could be optimistic, gave me a much clearer picture of
  the system than a perfect-looking number would.
* **Working in small, committed steps.** Committing each milestone myself made it easy to
  see what changed, review it, and understand the project as it grew.
* **How to work with an AI assistant effectively:**
  * give clear goals and constraints;
  * ask it to explain before it builds;
  * review what it produces;
  * push back when something is wrong;
  * keep the important decisions for myself.

Overall, this project gave me hands-on experience with the full path of a real RAG
application: PDF parsing, chunking, embeddings and vector search, LLM function calling,
API design, testing and evaluation. I now understand far better how such a system is
built, where it breaks, and how to make it reliable.
