"""Concurrent student-sheet pipeline with atomic queue claiming and review safeguards.

The configured vision model reads handwriting; scoring.py alone calculates marks. Each worker owns
its own SQLAlchemy session. Uncertain or malformed readings go to manual review.
"""
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

from app.core.config import settings
from app.core.database import SessionLocal
from app.models import Answer, Submission
import json

from app.rag import grader as rag_grader
from app.rag.embeddings import get_embedder
from app.rag.retrieve import KnowledgeIndex
from app.services import judge, llm_service, scoring

MIME = {
    ".pdf": "application/pdf",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
}


def _mark_for_review(sub, reason: str, detail: str = "Whole sheet") -> None:
    sub.status = "needs_review"
    sub.review_reason = str(reason)[:2000]
    sub.review_detail = str(detail)[:255]


def _confidence(value) -> float:
    """Convert provider confidence to a safe 0..1 float."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if value != value:  # NaN
        return 0.0
    return max(0.0, min(1.0, value))


def _collect(raw_answers, expected: set[int]) -> tuple[dict, set]:
    """Keep the first valid entry per question number. Conflicting duplicates are reported, not silently accepted."""
    found, duplicates = {}, set()
    for item in raw_answers:
        if not isinstance(item, dict):
            continue
        try:
            number = int(item.get("number"))
        except (TypeError, ValueError):
            continue
        if number not in expected:
            continue
        if number in found:
            duplicates.add(number)
        else:
            found[number] = item
    return found, duplicates


def _value(item):
    """None = could not be read, "" = left blank, otherwise the text."""
    if not isinstance(item, dict) or item.get("answer") is None:
        return None
    return str(item["answer"]).strip()


def _same_reading(first, second, qtype: str) -> bool:
    a, b = _value(first), _value(second)
    if a is None or b is None:
        return a is None and b is None
    if str(qtype).lower() == "numeric":
        x, y = scoring.to_number(a), scoring.to_number(b)
        if x is not None and y is not None:
            return abs(x - y) <= settings.NUMERIC_TOLERANCE
        return a.casefold() == b.casefold()
    return scoring.norm_mcq(a) == scoring.norm_mcq(b)


def _roll_key(value) -> str:
    return re.sub(r"\s+", "", str(value or "")).upper()


def recover_stuck(db, exam_id: int | None = None) -> list[int]:
    """Sheets that never finished, for example because the server stopped in the middle of a batch.

    A sheet that has been 'reading' for longer than STALE_MINUTES is put back to 'queued'. Returns the ids of every
    queued sheet so the caller can run them. Running a sheet twice is safe: the claim in process_submission is atomic.
    """
    cutoff = datetime.utcnow() - timedelta(minutes=settings.STALE_MINUTES)
    stale = db.query(Submission).filter(Submission.status == "reading", Submission.updated_at < cutoff)
    queued = db.query(Submission.id).filter(Submission.status == "queued")
    if exam_id is not None:
        stale, queued = stale.filter(Submission.exam_id == exam_id), queued.filter(Submission.exam_id == exam_id)
    stale.update({Submission.status: "queued"}, synchronize_session=False)
    db.commit()
    return [row[0] for row in queued.order_by(Submission.id)]


def _claim_submission(db, sub_id: int) -> bool:
    """Atomically claim only queued work; prevents two workers scoring one sheet."""
    changed = (
        db.query(Submission)
        .filter(Submission.id == sub_id, Submission.status == "queued")
        .update(
            {Submission.status: "reading"},
            synchronize_session=False,
        )
    )
    db.commit()
    return changed == 1


def uses_concept_grader(q) -> bool:
    """Descriptive answers, and any text answer whose key is a whole sentence, are marked idea by idea.

    An exact string match can never work for 'A noun is a word that names a person, place or thing', so those keys are
    graded by meaning. One- or two-word keys keep the strict (but spelling-tolerant) text match."""
    if q.type == "Descriptive":
        return True
    key = (q.model_answer or "").strip() or str(q.correct_answer or "").strip()
    return q.type in {"ShortAnswer", "FillBlank"} and len(key.split()) >= 6


def _grade_descriptive(q, answer_text: str, index, index_error: str | None, embedder=None) -> dict:
    """Retrieve evidence for one question and let the grader judge the transcribed answer."""
    payload = rag_grader.question_payload(q)
    hits = []
    if index_error is not None and not payload["model_answer"].strip():
        return {"result": "unreadable", "marks": 0.0, "feedback": "", "citations": [], "retrieval_score": None,
                "needs_review": True, "review_reason": index_error}
    if index is not None:
        try:
            hits = index.search_many(rag_grader.retrieval_queries(payload), settings.RAG_TOP_K)
        except Exception:
            hits = []   # the model answer or rubric is enough to grade; reference material only adds evidence
    return rag_grader.evaluate(payload, answer_text, hits, embedder=embedder)


def process_submission(sub_id: int) -> None:
    """Process one queued sheet. Duplicate worker calls safely become no-ops."""
    db = SessionLocal()
    try:
        sub = db.get(Submission, sub_id)
        if sub is None or sub.status != "queued":
            return

        if not _claim_submission(db, sub_id):
            return

        # Refresh after the atomic claim so this session sees the committed state.
        db.expire_all()
        sub = db.get(Submission, sub_id)
        if sub is None:
            return

        sub.review_reason = None
        sub.review_detail = None

        exam = sub.exam
        questions = list(exam.questions)
        if not questions:
            _mark_for_review(sub, "This exam has no saved questions.")
            db.commit()
            return

        path = Path(sub.stored_path)
        suffix = path.suffix.lower()
        if suffix not in MIME or not path.is_file():
            _mark_for_review(
                sub,
                f"Unsupported or missing answer-sheet file: {suffix or 'unknown'}",
            )
            db.commit()
            return

        # Include question wording and options as context. Never send the answer key:
        # the model's job is transcription, not deciding whether an answer is correct.
        question_context = [
            {
                "number": q.number,
                "type": q.type,
                "text": q.text or "",
            }
            for q in questions
        ]

        try:
            read = llm_service.parse_sheet(
                path.read_bytes(), MIME[suffix], question_context
            )
            if not isinstance(read, dict):
                raise ValueError("The reader returned an invalid response.")
            raw_answers = read.get("answers")
            if not isinstance(raw_answers, list):
                raise ValueError("The reader did not return an answers list.")
        except Exception as exc:
            _mark_for_review(sub, f"The AI could not process this sheet: {exc}")
            db.commit()
            return

        second, second_error = None, None
        if settings.SECOND_READ:
            # A model's own confidence is only its opinion. Reading the sheet again at a lower resolution and
            # comparing the two readings catches errors the confidence number does not.
            try:
                second = llm_service.parse_sheet(
                    path.read_bytes(), MIME[suffix], question_context, max_dim=settings.SECOND_READ_MAX_DIM
                )
                if not isinstance(second, dict) or not isinstance(second.get("answers"), list):
                    raise ValueError("no answers list")
            except Exception as exc:
                second, second_error = None, str(exc)

        roll = read.get("roll_no")
        sub.roll_no = (
            str(roll).strip()[:50]
            if roll is not None and str(roll).strip()
            else None
        )
        name = read.get("name")
        sub.student_name = str(name).strip()[:120] if name else None

        reasons, review_items = [], []
        unreadable_found = False
        rag_index, rag_error, embedder = None, None, None
        if any(uses_concept_grader(q) or q.type in judge.REFERENCE_TYPES for q in questions):
            try:
                embedder = get_embedder()
            except Exception:
                embedder = None   # grading still works from word matching and the AI check
            try:
                if embedder is not None:
                    rag_index = KnowledgeIndex.load(db, exam.id, embedder)
            except Exception as exc:  # reference material unusable: model answers still grade, otherwise teacher review
                rag_error = str(exc)
        # Some vision models omit confidence despite returning a legible value.
        # Use a conservative default in that case; never invent a missing ID.
        roll_conf_raw = read.get("roll_confidence")
        roll_conf = _confidence(roll_conf_raw if roll_conf_raw is not None else (0.75 if sub.roll_no else 0.0))
        if not sub.roll_no or roll_conf < settings.MIN_CONFIDENCE:
            reasons.append("Roll number unreadable")
            review_items.append("Roll number")
        else:
            duplicate = (
                db.query(Submission)
                .filter(
                    Submission.exam_id == exam.id,
                    Submission.roll_no == sub.roll_no,
                    Submission.id != sub.id,
                    Submission.status.in_(["done", "needs_review"]),
                )
                .first()
            )
            if duplicate:
                reasons.append(f"Duplicate roll number {sub.roll_no}")
                review_items.append("Roll number")

        if second_error is not None:
            reasons.append(f"The second reading failed: {second_error[:150]}")
            review_items.append("Second reading")
        if second is not None and sub.roll_no and _roll_key(second.get("roll_no")) != _roll_key(sub.roll_no):
            reasons.append("Roll number differs between two readings")
            review_items.append("Roll number")

        # Keep the first valid occurrence. Conflicting duplicate question numbers
        # are treated as unreadable instead of silently accepting the last value.
        expected = {q.number for q in questions}
        found, duplicate_numbers = _collect(raw_answers, expected)
        if second is not None:
            found2, _ = _collect(second["answers"], expected)
            disagree = {q.number for q in questions if not _same_reading(found.get(q.number), found2.get(q.number), q.type)}
            if disagree:
                reasons.append("Two readings of some answers disagree")
                duplicate_numbers = duplicate_numbers | disagree  # treated exactly like an unreadable answer

        db.query(Answer).filter(
            Answer.submission_id == sub.id
        ).delete(synchronize_session=False)

        total = 0.0
        answer_rows = []
        for q in questions:
            item = found.get(q.number)
            if q.number in duplicate_numbers:
                given, confidence = None, 0.0
            elif item is None:
                given, confidence = None, 0.0
            else:
                given = item.get("answer")
                raw_confidence = item.get("confidence")
                confidence = _confidence(
                    raw_confidence if raw_confidence is not None
                    else (1.0 if given is not None and str(given).strip() == "" else 0.75 if given is not None else 0.0)
                )

            extra = {}
            if (uses_concept_grader(q) and given is not None and str(given).strip()
                    and confidence >= settings.MIN_CONFIDENCE):
                graded = _grade_descriptive(q, str(given), rag_index, rag_error, embedder)
                result, marks = graded["result"], graded["marks"]
                extra = {
                    "feedback": graded["feedback"] or None,
                    "citations_json": json.dumps(graded["citations"]) if graded["citations"] else None,
                    "retrieval_score": graded["retrieval_score"],
                    "needs_review": graded["needs_review"],
                }
                if graded["needs_review"]:
                    review_items.append(f"Q{q.number}")
                    reasons.append(f"Q{q.number} AI grade needs a teacher check: {graded['review_reason']}")
            else:
                result, marks = scoring.score_answer(
                    q, given, confidence, exam.negative_marking
                )
                if result == "unreadable":
                    review_items.append(f"Q{q.number}")
                    unreadable_found = True
            total += marks
            answer_rows.append(
                Answer(
                    submission_id=sub.id,
                    question_number=q.number,
                    student_answer="" if given is None else str(given).strip()[:4000],
                    correct_answer=q.correct_answer,
                    result=result,
                    marks=marks,
                    confidence=confidence,
                    **extra,
                )
            )

        # Steps 2 and 3 of the marking flow for every answer the key did not accept: look in the reference material, then
        # let an AI examiner judge it from the question. Written answers do this inside the grader already.
        if settings.AI_JUDGE or rag_index is not None:
            total += _second_look(questions, answer_rows, found, rag_index, exam.negative_marking, review_items, reasons)

        db.add_all(answer_rows)
        sub.total_score = max(0.0, total)

        if review_items:
            if unreadable_found:
                reasons.append("Some answers unreadable")
            _mark_for_review(sub, "; ".join(dict.fromkeys(reasons)), ", ".join(dict.fromkeys(review_items)))
        else:
            sub.status = "done"
            sub.review_reason = None
            sub.review_detail = None

        db.commit()

    except Exception as exc:
        db.rollback()
        # Preserve the per-sheet failure; one bad upload must not stop the batch.
        try:
            sub = db.get(Submission, sub_id)
            if sub is not None and sub.status != "done":
                _mark_for_review(sub, f"Unexpected processing error: {exc}")
                db.commit()
        except Exception:
            db.rollback()
    finally:
        db.close()


def _second_look(questions, answer_rows, found, rag_index, negative_marking, review_items, reasons) -> float:
    """Re-examine answers the teacher's key marked wrong. Returns the change in the sheet's total marks.

    1. REFERENCE: a short text answer that the uploaded books/notes state for this question is correct.
    2. QUESTION:  anything still unresolved goes to an AI examiner in one batch, which judges it from the question itself
                  (correct / partial / wrong). It can only raise a mark; an unclear or failed AI call leaves the key's verdict.
    One-value answers (option, true/false, number, date, matching) that the AI accepts against the key are flagged for the
    teacher, because the key is normally authoritative for them (AI_JUDGE_FLAG_OVERRIDES)."""
    by_number = {q.number: q for q in questions}
    rows = {a.question_number: a for a in answer_rows}
    step = float(settings.RAG_MARK_STEP)
    delta, pending = 0.0, []
    for number, ans in rows.items():
        q = by_number.get(number)
        given = (ans.student_answer or "").strip()
        if q is None or ans.result != "wrong" or not given or (ans.confidence or 0) < settings.MIN_CONFIDENCE \
                or q.type == "Descriptive" or uses_concept_grader(q):
            continue
        hits = []
        if rag_index is not None and q.type in judge.REFERENCE_TYPES:
            try:
                hits = rag_index.search_many([f"{q.text} {given}"], settings.RAG_TOP_K)
            except Exception:
                hits = []
            sentence = judge.reference_supports(given, q.text, hits)
            if sentence:
                delta += float(q.marks) - ans.marks
                ans.result, ans.marks = "correct", float(q.marks)
                ans.feedback = f'Not in the answer key, but the reference material says: "{sentence}"'
                continue
        if settings.AI_JUDGE:
            pending.append({"n": number, "type": q.type, "max": float(q.marks), "question": (q.text or "")[:600],
                            "key": (q.correct_answer or "")[:300], "student": given[:600],
                            "context": [h.text[:300] for h in hits[:2]]})
    if not pending:
        return delta
    try:
        verdicts = judge.judge_batch(pending, rag_grader._default_chat)
    except Exception:
        return delta
    for number, d in verdicts.items():
        q, ans = by_number[number], rows[number]
        if d["verdict"] == "wrong":
            ans.feedback = f"Checked against the key, the reference and the question: wrong. {d['reason']}".strip()
            continue
        new_marks = judge.marks_for(d, float(q.marks), step)
        if new_marks <= 0:
            continue
        delta += new_marks - ans.marks
        ans.result, ans.marks = d["verdict"], new_marks
        ans.feedback = f"Not matching the key; the AI examiner judged it {d['verdict']} from the question. {d['reason']}".strip()
        if q.type in judge.CLOSED_TYPES and settings.AI_JUDGE_FLAG_OVERRIDES:
            ans.needs_review = True
            review_items.append(f"Q{number}")
            reasons.append(f"Q{number} accepted by the AI against the key - please confirm")
    return delta


def run_batch(ids: list[int]) -> None:
    """Run local vision jobs sequentially; retain bounded concurrency for cloud providers.

    Ollama is a local model server and multiple image-generation/vision requests can
    compete for the same RAM/VRAM. Sequential processing avoids that resource spike.
    Each submission is isolated, so a failure never prevents later sheets from running.
    """
    if not ids:
        return

    if str(settings.LLM_PROVIDER).lower() == "ollama":
        for sub_id in ids:
            try:
                process_submission(sub_id)
            except Exception:
                # process_submission normally records its own error; continue the batch
                # even if an unexpected exception escapes.
                continue
        return

    try:
        workers = int(os.getenv("PROCESSING_WORKERS", "2"))
    except (TypeError, ValueError):
        workers = 2
    workers = max(1, min(workers, 5, len(ids)))

    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="sheet-worker"
    ) as pool:
        futures = [pool.submit(process_submission, sub_id) for sub_id in ids]
        for future in as_completed(futures):
            future.result()
