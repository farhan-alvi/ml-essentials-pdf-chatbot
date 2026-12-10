"""Step 4-7: from a question to an answer with sources.

    question
      -> hybrid search (FAISS + BM25) for the best chunks
      -> relevance gate: nothing related in the book? answer "I don't know" (no LLM call)
      -> LLM reads the chunks; may call calculator tools (Python does the maths)
      -> answer text + the sources it cited (+ the formula used by a calculation)
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field

from app.calc.formulas import TOOLS, run_tool
from app.llm.client import LLMClient, LLMError, LLMTurn
from app.qa.prompts import IDK_ANSWER, SYSTEM_PROMPT, build_user_prompt, format_context_block
from app.retrieval.index import LABEL_RE, Hit, SearchIndex

log = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 4
# Cosine similarity (bge-small) below which no chunk is considered related to the
# question. Real questions about the book score 0.6-0.85, off-topic ones 0.40-0.48.
RELEVANCE_MIN = 0.50

# greetings / thanks / small talk: answered politely without searching or citing pages.
# A message counts as small talk only if EVERY word is a small-talk word, so a real
# question such as "thanks, and what is lasso?" still goes to the book.
SMALL_TALK_WORDS = set("""
hi hello hey hiya yo hola salam assalamualaikum greetings good morning afternoon evening night day
thanks thank thx ty thankyou you so very much a lot many again really
ok okay okey k kk alright fine cool nice great awesome perfect got it understood sure yes yeah
bye goodbye see later cya take care
how are doing who what can do help is this the bot your name
bro sir dear brother friend please and for all that's thats
""".split())
BOOK = "the book \"Machine Learning Essentials\""
SMALL_TALK_REPLIES = {
    "thanks": f"You're welcome! Feel free to ask me anything else about {BOOK}.",
    "bye": f"Goodbye! Come back any time you have a question about {BOOK}.",
    "how_are_you": f"I'm doing well, thanks for asking! What would you like to know about {BOOK}?",
    "about": (f"I'm a chatbot that answers questions about {BOOK} only. I can read its text, "
              "tables, figures and formulas, do calculations with the book's formulas, and I show "
              "the section and page for every answer. Try: \"Which algorithms are slow to scale "
              "to big data?\""),
    "ok": f"Great! Ask me another question about {BOOK} whenever you're ready.",
    "hello": (f"Hello! I answer questions about {BOOK} only, using its text, tables, figures and "
              "formulas. Try: \"Which algorithms are slow to scale to big data?\""),
}


def small_talk_reply(message: str) -> str | None:
    """A fitting reply if the message is only a greeting / thanks / goodbye / 'ok', else None."""
    words = re.findall(r"[a-z']+", message.lower())
    if not words or len(words) > 8 or re.search(r"\d", message):
        return None
    if not all(w in SMALL_TALK_WORDS for w in words):
        return None
    text = " ".join(words)
    if re.search(r"\b(thanks?|thx|ty|thankyou)\b", text):
        return SMALL_TALK_REPLIES["thanks"]
    if re.search(r"\b(bye|goodbye|cya|see you|take care)\b", text):
        return SMALL_TALK_REPLIES["bye"]
    if "how are" in text:
        return SMALL_TALK_REPLIES["how_are_you"]
    if re.search(r"\b(who|what|help|name)\b", text):
        return SMALL_TALK_REPLIES["about"]
    if re.search(r"\b(hi|hello|hey|hiya|yo|hola|salam|assalamualaikum|greetings|morning|afternoon|evening)\b", text):
        return SMALL_TALK_REPLIES["hello"]
    if re.search(r"\b(ok|okay|okey|k|kk|alright|fine|cool|nice|great|awesome|perfect|got|understood|sure|yes|yeah)\b", text):
        return SMALL_TALK_REPLIES["ok"]
    return None


IDK_RE = re.compile(r"^\W*(i\s+(?:do\s+not|don['’]t)\s+know)", re.IGNORECASE)
CITE_GROUP_RE = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]")


@dataclass
class Source:
    section: str
    page: int
    type: str
    label: str = ""

    def key(self) -> tuple:
        return (self.section, self.page, self.type, self.label)


@dataclass
class AnswerResult:
    answer: str
    sources: list[Source]
    found: bool
    debug: dict = field(default_factory=dict)


def tool_declarations() -> list[dict]:
    return [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in TOOLS.values()]


class QAPipeline:
    def __init__(self, index: SearchIndex, llm: LLMClient | None, top_k: int = 8, relevance_min: float = RELEVANCE_MIN):
        self.index = index
        self.llm = llm
        self.top_k = top_k
        self.relevance_min = relevance_min

    # -- public -------------------------------------------------------------------
    def ask(self, question: str) -> AnswerResult:
        t0 = time.perf_counter()
        question = question.strip()
        reply = small_talk_reply(question)
        if reply:
            return AnswerResult(reply, [], False, {
                "retrieved": [], "timing_s": {"search": 0.0, "total": round(time.perf_counter() - t0, 3)},
                "tool_calls": [], "tokens": {"input": 0, "output": 0}, "gate": "small talk"})
        hits = self.index.search(question, self.top_k)
        t_search = time.perf_counter() - t0
        debug: dict = {
            "retrieved": [self._hit_info(i, h) for i, h in enumerate(hits, 1)],
            "timing_s": {"search": round(t_search, 3)},
            "tool_calls": [],
            "tokens": {"input": 0, "output": 0},
        }

        names_item = bool(LABEL_RE.search(question))
        best = max((h.vector_score for h in hits), default=0.0)
        if not hits or (best < self.relevance_min and not names_item):
            debug["gate"] = f"best similarity {best:.2f} < {self.relevance_min}: nothing related in the book"
            debug["timing_s"]["total"] = round(time.perf_counter() - t0, 3)
            return AnswerResult(IDK_ANSWER, [], False, debug)

        if self.llm is None:
            raise LLMError("No LLM is configured (set GEMINI_API_KEY in .env).")

        blocks = [format_context_block(f"S{i}", h.chunk.kind, h.chunk.section, h.chunk.page, h.chunk.label, h.chunk.text)
                  for i, h in enumerate(hits, 1)]
        messages = [self.llm.user_message(build_user_prompt(question, blocks))]
        tool_runs: list[tuple[str, dict, dict]] = []

        t1 = time.perf_counter()
        turn = self._call(messages, debug, with_tools=True)
        rounds = 0
        while turn.tool_calls and rounds < MAX_TOOL_ROUNDS:
            rounds += 1
            results = []
            for call in turn.tool_calls:
                output = run_tool(call.name, call.args)
                tool_runs.append((call.name, call.args, output))
                debug["tool_calls"].append({"tool": call.name, "args": call.args, "output": output})
                results.append((call, output))
            messages.append(turn.raw_content)
            messages.append(self.llm.tool_results_message(results))
            turn = self._call(messages, debug, with_tools=rounds < MAX_TOOL_ROUNDS)
        debug["timing_s"]["llm"] = round(time.perf_counter() - t1, 3)
        debug["llm_rounds"] = rounds + 1

        result = self._finish(turn.text, hits, tool_runs, debug)
        debug["timing_s"]["total"] = round(time.perf_counter() - t0, 3)
        return result

    # -- internals ----------------------------------------------------------------
    def _call(self, messages: list, debug: dict, with_tools: bool) -> LLMTurn:
        turn = self.llm.generate(SYSTEM_PROMPT, messages, tool_declarations() if with_tools else [])
        debug["tokens"]["input"] += turn.input_tokens
        debug["tokens"]["output"] += turn.output_tokens
        if getattr(turn, "model", ""):
            debug["model"] = turn.model
        return turn

    @staticmethod
    def _hit_info(rank: int, h: Hit) -> dict:
        c = h.chunk
        return {"tag": f"S{rank}", "id": c.id, "type": c.kind, "section": c.section, "page": c.page,
                "label": c.label, "similarity": round(h.vector_score, 3), "text": c.text,
                "image": c.image, "rows": c.rows}

    def _finish(self, text: str, hits: list[Hit], tool_runs: list[tuple[str, dict, dict]], debug: dict) -> AnswerResult:
        successful = []
        for name, args, output in tool_runs:
            if "error" in output:
                continue
            # a weak model sometimes "calculates" a bare number (e.g. "0") for a look-up
            # question: that is not a calculation, so it is not shown as working
            if name == "evaluate_expression" and not re.search(r"\d\s*[-+*/×÷^]\s*[\d(]|[a-z]\(", str(args.get("expression", ""))):
                continue
            if any(o.get("working") == output.get("working") for _, _, o in successful):
                continue
            successful.append((name, args, output))
        if not text.strip():
            if not successful:
                raise LLMError("The LLM returned an empty answer.")
            text = "Result of the calculation with the book's formula:"

        if IDK_RE.match(text) and not successful:
            return AnswerResult(self._clean(text) or IDK_ANSWER, [], False, debug)

        # sources the LLM cited ([S1], [S2, S4] ...)
        cited: list[int] = []
        for group in CITE_GROUP_RE.findall(text):
            for tag in re.findall(r"S(\d+)", group):
                idx = int(tag) - 1
                if 0 <= idx < len(hits) and idx not in cited:
                    cited.append(idx)
        sources: list[Source] = []
        for idx in cited:
            c = hits[idx].chunk
            sources.append(Source(c.section, c.page, c.kind, c.label))
        # the formula / model a calculation used
        for _, _, output in successful:
            src = output.get("source")
            if src:
                sources.append(Source(src["section"], src["page"], src["type"], src.get("label", "")))
        if not sources and hits:  # answered but forgot to cite: fall back to the best chunk
            c = hits[0].chunk
            sources.append(Source(c.section, c.page, c.kind, c.label))
            debug["note"] = "LLM gave no citation; top search result used as source"

        unique: list[Source] = []
        for s in sources:
            if s.key() not in {u.key() for u in unique}:
                unique.append(s)

        answer = self._clean(text)
        if successful:
            workings = "\n\n".join(o["working"] for _, _, o in successful)
            # the LLM writes the labels of free-form calculations; hide its internal [S#] tags
            workings = re.sub(r"\s*\(?\[?\bS\d+\]?\)?(?=[\s:,.)]|$)", "", workings)
            answer += "\n\nWorking (calculated in Python with the book's formula):\n" + workings
        return AnswerResult(answer, unique, True, debug)

    @staticmethod
    def _clean(text: str) -> str:
        text = CITE_GROUP_RE.sub("", text)
        text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)
        text = re.sub(r"[,;]+([.!?])", r"\1", text)  # "zero, [S1]." -> "zero."
        text = re.sub(r"\$([^$\n]{1,60})\$", r"\1", text)  # LaTeX "$k=15$" -> "k=15"
        for latex, plain in ((r"\hat{y}", "ŷ"), (r"\times", "×"), (r"\cdot", "·"), (r"\approx", "≈")):
            text = text.replace(latex, plain)
        text = re.sub(r"[ \t]{2,}", " ", text)
        return text.strip()
