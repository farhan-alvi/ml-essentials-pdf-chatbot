# How I used AI

> **Note to self before submitting:** read this file and change anything that does not
> match what I did. The task asks for this in my own words.

## Tools I used

| Tool | What for |
|---|---|
| **Claude Code** (Anthropic, model Claude Opus, in the Claude desktop app) | Reading the task and the book with me, designing the pipeline, writing almost all of the code, tests and documentation, running and debugging everything, and writing the 18 figure descriptions from rendered images (acting as the vision model) |
| **Gemini `gemini-3.5-flash`** (Google AI Studio, free tier) | The LLM *inside* the chatbot: it reads the retrieved chunks and writes the answers. Not used to write code |
| **BAAI/bge-small-en-v1.5** | Local embedding model for search (a model, not an assistant) |

## What the AI mostly wrote, and what I did myself

**The AI (Claude Code) wrote most of the code:** the PDF extraction (`app/ingest/extract.py`),
chunker, hybrid search, calculators, Gemini client, pipeline, FastAPI app, web page, tests,
evaluation script and first drafts of all four Markdown documents.

**What I did / decided myself:**
* Chose **Gemini** as the LLM provider (the AI had suggested Groq first, see below).
* Agreed to install Python 3.12 and to the overall plan; gave the instruction to work in
  small milestones and to stop for a **git commit at each milestone**, which I made myself
  in VS Code (so the history shows the build step by step).
* Created the Gemini API key and kept it only in `.env`.
* Ran the app myself, asked the test questions in the web page and checked the answers and
  sources against the PDF.
* _[Add here anything you changed or wrote yourself, e.g. edits to the README or test
  questions you added.]_

**How I made sure I understand it:** _[write 2-3 sentences in your own words, e.g. "I can
explain why tables are turned into one sentence per row, why the relevance gate uses 0.50,
and how a calculation goes from Gemini's function call to Python and back."]_

## One AI idea I did not accept, and why

The AI recommended **Groq (Llama 3.3 70B)** as the LLM. I chose **Google Gemini** instead,
because I preferred to use Google AI Studio's free key. The code keeps the LLM behind a small
interface (`app/llm/client.py`), so this choice did not affect the rest of the design.

_[If you rejected or changed other suggestions, add them here.]_

## Mistakes the AI made, and how they were found

1. **It used an LLM model that no longer exists for new users.** The first default was
   `gemini-2.5-flash`. The first real request failed with `404 NOT_FOUND ... no longer
   available to new users`. We listed the models available to the key and switched to
   `gemini-3.5-flash`. Found by running the pipeline end to end, not by reading code.
2. **It wrote a test answer into a figure description.** The first description of Figure
   7.1.1 included the example "income above 40k with a debt ratio of 0.5 is rejected", which
   is word for word one of the hiring team's test questions. That would have made the figure
   test meaningless, so it was removed. The description now only states the tree's four
   rules, and the chatbot has to apply them itself.
3. **Bugs in the formula extraction that the code review did not catch.**
   * A regular-expression back-reference (`\1`) was corrupted when the code was edited
     through a shell command.
   * `Rect.intersects()` in PyMuPDF ignores zero-height rectangles, and fraction bars have
     zero height.

   Both were found by printing what was extracted for the four numbered equations: the
   sigmoid still came out as `sigmoid(z) = 1 1 + e−z`. Now it is
   `sigmoid(z) = (1) / (1 + e^(−z))`, and a test checks it.
4. **It used up the free daily quota and did not handle it.** The first full evaluation run
   sent about 50 requests, but a free key allows only 20 per day for `gemini-3.5-flash`.
   The client's retry logic treated "daily quota used up" like a short rate limit and kept
   retrying the same model. I saw this as a long `429 RESOURCE_EXHAUSTED` error in the web
   page and reported it. The fix: the client now reads which quota was hit and switches to
   fallback models (`gemini-3.5-flash-lite`, ...), and the error message is now readable.
5. **A wrong expectation in a test.** The AI assumed the book has 9 worked examples. The
   test failed, and a recount showed there are 10. The test was wrong, not the code.

## What I learned from using it this way

_[Your own words, e.g. that the tip "look at what your tool extracts from each page" was
the most valuable: most problems (split table rows, broken formulas, figures floating into
the next section) were only visible in the extraction report, not in the final answers.]_
