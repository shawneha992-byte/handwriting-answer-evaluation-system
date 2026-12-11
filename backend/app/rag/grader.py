"""Grade one descriptive answer against a rubric and retrieved evidence.

The LLM only proposes per-criterion marks with citations. This module then decides what is allowed to count:
marks are clamped to each criterion's maximum, rounded to a step, and a mark with no supporting source is
withheld and sent to the teacher. The student's text is untrusted data, never instructions.
"""
import json
import re
from dataclasses import dataclass
from typing import Callable

from app.core.config import settings
from app.rag import concepts
from app.rag.retrieve import Hit

INJECTION = re.compile(
    r"ignore\s+(all|any|the|previous|above|prior)|disregard\s+(all|the|previous)|give\s+(me\s+)?(full|maximum|max)\s+marks|"
    r"system\s+prompt|you\s+are\s+now|award\s+(me\s+)?(full|maximum)", re.I)


@dataclass
class Criterion:
    name: str
    marks: float


def parse_rubric(rubric_json: str | None, total_marks: float) -> list[Criterion]:
    """Rubric is stored as JSON: [{"criterion": "...", "marks": 2}]. No rubric means one criterion worth all the marks."""
    items = []
    if rubric_json:
        try:
            items = json.loads(rubric_json)
        except (ValueError, TypeError):
            items = []
    out = []
    for item in items if isinstance(items, list) else []:
        try:
            name, marks = str(item["criterion"]).strip(), float(item["marks"])
        except (KeyError, TypeError, ValueError):
            continue
        if name and marks > 0:
            out.append(Criterion(name, marks))
    return out or [Criterion("Correctness and completeness", float(total_marks))]


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _default_chat(prompt: str) -> dict:
    """Use LangChain ChatOllama for strict JSON grading; the vision model remains for handwriting OCR."""
    try:
        from langchain_ollama import ChatOllama
        model = ChatOllama(
            model=settings.GRADER_MODEL,
            base_url=settings.OLLAMA_URL,
            temperature=0,
            format="json",
        )
        response = model.invoke(prompt)
        content = response.content if hasattr(response, "content") else str(response)
        if isinstance(content, list):
            content = "".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content)
        parsed = json.loads(str(content))
        if not isinstance(parsed, dict):
            raise ValueError("Ollama grader did not return a JSON object")
        return parsed
    except Exception as exc:
        raise RuntimeError(f"LangChain/Ollama descriptive grader failed: {exc}") from exc


def _cited_chunks(idea_stems: list[str], hits: list[Hit]) -> list[int]:
    """Reference chunks that actually mention this idea (used for citations)."""
    if not idea_stems:
        return []
    probe = concepts.Idea("", 0.0, stems=idea_stems)
    return [h.chunk_id for h in hits if concepts._lexical(probe, h.text, {}) >= 0.5]


def _supported_extras(extras: list[str], hits: list[Hit], embedder) -> list[str]:
    """Student statements that matched no expected idea but are backed by the reference material."""
    if not extras or not hits:
        return []
    ref = list(dict.fromkeys(s for h in hits for s in concepts.split_ideas(h.text, limit=40)))
    if not ref:
        return []
    vecs = concepts._embed(embedder, extras + ref)
    supported = []
    for n, seg in enumerate(extras):
        seg_stems = set(concepts.content_stems(seg))
        ok = False
        for k, sentence in enumerate(ref):
            if concepts._conflict(sentence, seg):
                continue
            ref_stems = concepts.content_stems(sentence)
            covered = sum(1 for t in seg_stems if any(concepts._same_word(t, r) for r in ref_stems)) / max(1, len(seg_stems))
            sem = float(vecs[len(extras) + k] @ vecs[n]) if vecs is not None else 0.0
            if covered >= 0.75 or (sem >= settings.RAG_SEM_HIGH and covered >= 0.4):   # similarity alone is not proof
                ok = True
                break
        if ok:
            supported.append(seg)
    return supported


def evaluate(question: dict, student_answer: str, hits: list[Hit], chat: Callable[[str], dict] | None = None,
             embedder=None) -> dict:
    """question: {"text", "marks", "model_answer", "rubric": [Criterion]}.

    Marks are earned idea by idea (see concepts.py), so a half-right answer gets half the marks. Returns the marks and
    the evidence behind them.
    """
    rubric: list[Criterion] = question["rubric"]
    total = float(question["marks"])
    model_answer = str(question.get("model_answer") or "")
    step = float(settings.RAG_MARK_STEP)
    base = {"max_marks": total, "criteria": [], "feedback": "", "citations": [], "confidence": None,
            "retrieval_score": max((h.vector_score for h in hits), default=None)}

    if not student_answer or not student_answer.strip():
        return {**base, "result": "unanswered", "marks": 0.0, "needs_review": False, "review_reason": ""}

    flags: list[str] = []
    if INJECTION.search(student_answer):
        flags.append("The answer contains text that looks like an instruction to the grader")

    named = [(c.name, c.marks) for c in rubric] if len(rubric) >= 2 else []
    ideas, origin = concepts.make_ideas(named, model_answer, hits, question["text"], total, embedder)
    if not ideas:
        return {**base, "result": "unreadable", "marks": 0.0, "needs_review": True,
                "review_reason": "No model answer, rubric or reference material found for this question"}
    if origin == "reference material" and base["retrieval_score"] is not None and base["retrieval_score"] < settings.RAG_MIN_SCORE:
        flags.append("Reference material matched this question only weakly")

    extras = concepts.match_ideas(ideas, question["text"], student_answer, embedder,
                                  settings.RAG_SEM_HIGH, settings.RAG_SEM_LOW, settings.RAG_LEX_HIGH, settings.RAG_LEX_LOW)

    open_ids = [n for n, i in enumerate(ideas) if i.source in ("borderline", "none")]
    llm_used = False
    if open_ids:
        llm_used = concepts.llm_check(ideas, question["text"], student_answer, chat or _default_chat, only=open_ids,
                                        lex_low=settings.RAG_LEX_LOW, sem_high=settings.RAG_SEM_HIGH, lex_high=settings.RAG_LEX_HIGH)
        if not llm_used:
            unresolved = [i for i in ideas if i.source == "borderline"]
            if unresolved:
                flags.append(f"{len(unresolved)} borderline idea(s) were decided by similarity only (AI check unavailable)")

    if llm_used:
        disputed = [i for i in ideas if i.disputed]
        unconfirmed = [i for i in ideas if i.source == "borderline" and not i.disputed]
        if disputed:
            flags.append(f"The AI check and word matching disagree on {len(disputed)} idea(s)")
        if unconfirmed:
            flags.append(f"{len(unconfirmed)} borderline idea(s) could not be confirmed by the AI check")
    meaning_only = [i for i in ideas if i.meaning_only and i.level > 0]
    if meaning_only:
        flags.append(f"{len(meaning_only)} idea(s) were credited by meaning only, with no shared wording - please verify")
    concepts.settle_heads(ideas)

    # Step 2 and 3 for written answers. A statement that matched no idea in the key can still earn marks if (2) the reference
    # material states it, or (3) an AI examiner judges it true and relevant to the question. Either way it can only fill marks
    # the student has not already earned, so the total never exceeds the maximum.
    missing_marks = sum(i.marks * (1.0 - i.level) for i in ideas)
    bonus, bonus_lines = 0.0, []
    if missing_marks > 1e-9 and extras:
        avg = total / len(ideas)
        backed = _supported_extras(list(extras), hits, embedder)
        for seg in backed[:len(ideas)]:
            gain = min(avg, missing_marks - bonus)
            if gain <= 1e-9:
                break
            bonus += gain
            bonus_lines.append(f'Extra correct point backed by the reference: "{seg[:100]}"')
        left = [e for e in extras if e not in backed]
        if settings.AI_JUDGE and left and missing_marks - bonus > 1e-9:
            for seg, why in concepts.judge_statements(question["text"], left, chat or _default_chat)[:len(ideas)]:
                gain = min(avg, missing_marks - bonus)
                if gain <= 1e-9:
                    break
                bonus += gain
                bonus_lines.append(f'Extra point judged correct from the question (not in key or reference): "{seg[:100]}"'
                                   + (f" - {why}" if why else ""))

    criteria_out, cited_all, lines, awarded_total = [], [], [], 0.0
    for idea in ideas:
        earned = idea.marks * idea.level
        awarded_total += earned
        cited = _cited_chunks(idea.stems, hits)
        cited_all.extend(c for c in cited if c not in cited_all)
        verdict = {1.0: "Covered", 0.5: "Partly covered", 0.0: "Missing"}[idea.level]
        evidence = f' - student wrote: "{idea.best[:120]}"' if idea.best and idea.level > 0 else ""
        sims = "" if idea.sem is None else f", similarity {idea.sem:.2f}"
        reason = f"{verdict} [{idea.source}{sims}, word match {idea.lex:.2f}]{evidence}"[:300]
        criteria_out.append({"name": idea.text[:200], "max": round(idea.marks, 4), "awarded": round(earned, 4),
                             "cited": cited, "reason": reason})
        lines.append(f"{verdict}: {idea.text[:90]} ({earned:.2f}/{idea.marks:.2f}){evidence}")
    lines.extend(bonus_lines)
    awarded_total += bonus

    marks = _clamp(round(_clamp(awarded_total, 0.0, total) / step) * step, 0.0, total)
    if abs(awarded_total - total) < 1e-6:
        marks = total
    unresolved_share = sum(1 for i in ideas if i.source == "borderline") / len(ideas)
    confidence = 1.0 - 0.5 * unresolved_share if not llm_used else 1.0 - 0.25 * unresolved_share
    if confidence < settings.MIN_CONFIDENCE:
        flags.append("Grade rests mostly on borderline matches")

    names = {h.chunk_id: h for h in hits}
    result = "correct" if marks >= total - 1e-9 else "wrong" if marks <= 0 else "partial"
    return {**base, "result": result, "marks": marks, "criteria": criteria_out, "feedback": "\n".join(lines)[:1500],
            "citations": [{"chunk_id": c, "source": names[c].source, "page": names[c].page} for c in cited_all],
            "confidence": round(confidence, 3), "needs_review": bool(flags), "review_reason": "; ".join(dict.fromkeys(flags)),
            "ideas_source": origin}


def question_payload(q) -> dict:
    """Turn a Question row into the plain dict evaluate() expects. Works for any question type that has a text key."""
    key = (q.model_answer or "").strip() or str(q.correct_answer or "").strip()
    return {"text": q.text or "", "marks": float(q.marks), "model_answer": key,
            "rubric": parse_rubric(q.rubric_json, q.marks)}


def retrieval_queries(payload: dict) -> list[str]:
    """Retrieve from the question and the rubric, never from the student's answer, so a wrong answer cannot pull in
    material that merely agrees with it."""
    base = f"{payload['text']} {payload['model_answer']}".strip()
    rubric = payload["rubric"]
    return [base] + ([f"{payload['text']} {c.name}" for c in rubric] if len(rubric) > 1 else [])
