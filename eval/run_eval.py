"""Run the evaluation questions through the real pipeline (real Gemini calls) and grade them.

    python -m eval.run_eval                 # all questions
    python -m eval.run_eval --only F1 C3    # some questions
    python -m eval.run_eval --pause 4       # seconds between questions (free-tier rate limits)
    python -m eval.run_eval --regrade       # re-grade the saved answers (no API calls)

Writes eval/results.json (everything) and eval/results.md (summary table).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import defaultdict
from pathlib import Path

from app.config import settings
from app.ingest.build_index import load_or_build
from app.llm.client import GeminiClient, LLMError
from app.qa.pipeline import IDK_RE, QAPipeline
from app.retrieval.index import Embedder

HERE = Path(__file__).parent
CATEGORIES = ["text", "table", "figure", "calculation", "not_in_book"]


def grade(q: dict, answer: str, sources: list[dict]) -> tuple[bool, str]:
    text = answer.lower()
    if q["category"] == "not_in_book":
        if IDK_RE.match(answer) and not sources:
            return True, "said I don't know"
        return False, "answered a question that is not in the book"
    if IDK_RE.match(answer):
        return False, "said I don't know but the book has the answer"
    for group in q.get("must", []):
        if not any(word.lower() in text for word in group):
            return False, f"missing one of {group}"
    for word in q.get("must_not", []):
        if word.lower() in text:
            return False, f"contains '{word}'"
    pages = {s["page"] for s in sources}
    if q.get("pages") and not pages & set(q["pages"]):
        return False, f"sources {sorted(pages)} miss expected pages {q['pages']}"
    return True, "ok"


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", help="question ids to run")
    parser.add_argument("--pause", type=float, default=3.0, help="seconds to wait between questions")
    parser.add_argument("--regrade", action="store_true", help="re-grade eval/results.json without calling the LLM")
    args = parser.parse_args()

    if args.regrade:
        out = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
        spec = {q["id"]: q for q in json.loads((HERE / "questions.json").read_text(encoding="utf-8"))["questions"]}
        for row in out["results"]:
            if row["reason"] != "LLM error":
                row.update(spec[row["id"]])
                row["correct"], row["reason"] = grade(spec[row["id"]], row["answer"], row["sources"])
        (HERE / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        write_markdown(out)
        return

    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))["questions"]
    if args.only:
        questions = [q for q in questions if q["id"] in args.only]

    llm = GeminiClient(settings.gemini_api_key, settings.gemini_model, settings.llm_temperature,
                       settings.llm_timeout_s, settings.llm_max_retries,
                            fallback_models=settings.gemini_fallback_models)
    pipeline = QAPipeline(load_or_build(Embedder(settings.embedding_model)), llm, top_k=settings.top_k)

    results = []
    for i, q in enumerate(questions):
        if i:
            time.sleep(args.pause)
        try:
            r = pipeline.ask(q["question"])
            sources = [s.__dict__ for s in r.sources]
            ok, why = grade(q, r.answer, sources)
            row = {**q, "answer": r.answer, "sources": sources, "correct": ok, "reason": why,
                   "tools": [t["tool"] for t in r.debug.get("tool_calls", [])],
                   "seconds": r.debug.get("timing_s", {}).get("total"), "tokens": r.debug.get("tokens"), "model": r.debug.get("model", ""),
                   "retrieved": [(h["tag"], h["label"] or h["section"], h["page"], h["similarity"])
                                 for h in r.debug.get("retrieved", [])]}
        except LLMError as exc:
            row = {**q, "answer": f"ERROR: {exc}", "sources": [], "correct": False, "reason": "LLM error"}
        results.append(row)
        print(f"{'PASS' if row['correct'] else 'FAIL'} {q['id']:3s} {q['question'][:70]:70s} | {row['reason']}", flush=True)

    used = sorted({r.get("model") for r in results if r.get("model")})
    out = {"model": ", ".join(used) or settings.gemini_model, "embedding_model": settings.embedding_model,
           "run_at": time.strftime("%Y-%m-%d %H:%M"), "results": results}
    (HERE / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_markdown(out)


def write_markdown(out: dict) -> None:
    results = out["results"]
    by_cat = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)
    total_ok = sum(r["correct"] for r in results)
    lines = [f"# Evaluation results", "",
             f"Model that answered: `{out['model']}` · embeddings: `{out['embedding_model']}` · run: {out['run_at']}", "",
             f"**Overall: {total_ok} / {len(results)} correct ({100 * total_ok / max(len(results), 1):.0f}%)**", "",
             "| Category | Correct |", "|---|---|"]
    for cat in CATEGORIES:
        if by_cat[cat]:
            lines.append(f"| {cat} | {sum(r['correct'] for r in by_cat[cat])} / {len(by_cat[cat])} |")
    for cat in CATEGORIES:
        if not by_cat[cat]:
            continue
        lines += ["", f"## {cat}", "", "| ID | Question | Expected | Got | Sources | Result |", "|---|---|---|---|---|---|"]
        for r in by_cat[cat]:
            got = r["answer"].split("\n\nWorking")[0].replace("\n", " ").replace("|", "/")
            src = "; ".join(f"{s['label'] or s['type']} p.{s['page']}" for s in r["sources"]) or "none"
            mark = "✅" if r["correct"] else f"❌ {r['reason']}"
            lines.append(f"| {r['id']} | {r['question'].replace('|', '/')} | {r['expected'].replace('|', '/')} | {got} | {src} | {mark} |")
    (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{total_ok}/{len(results)} correct -> eval/results.md")


if __name__ == "__main__":
    main()
