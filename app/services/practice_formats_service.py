
import math

from app.core.config import settings
from app.db.client import get_db
from app.db.helpers import data_of

from app.ai import gemini
from app.ai.question_formats_generator import (
    generate_practice_questions,
)

from app.repositories import (
    question_repository,
    practice_repository,
)
from app.services.practice_service import (
    complete_idempotency_request,
    reserve_idempotency_request,
)


SUPPORTED_TYPES = {
    "mcq",
    "true_false",
    "short_answer",
    "long_answer",
}


def _resolve_max_marks(question_type: str, question: dict) -> float | int:
    """Return a positive numeric max_marks, forcing 1 for objective questions."""
    if question_type in {"mcq", "true_false"}:
        return 1
    raw = question.get("max_marks")
    if (
        isinstance(raw, (int, float))
        and not isinstance(raw, bool)
        and math.isfinite(raw)
        and raw > 0
    ):
        return raw
    return 1


def _select_topic_material_chunks(user_id, course_id, topic, document_id):
    db = get_db()

    # 1. Prefer passages explicitly linked to this topic inside the chosen document.
    try:
        links_result = (
            db.table("topic_chunk_links")
            .select("chunk_id")
            .eq("user_id", user_id)
            .eq("course_id", course_id)
            .eq("topic_id", topic["id"])
            .eq("document_id", document_id)
            .execute()
        )
        linked_ids = list(
            dict.fromkeys(
                row["chunk_id"]
                for row in (links_result.data or [])
                if row.get("chunk_id")
            )
        )
        if linked_ids:
            chunks_result = (
                db.table("document_chunks")
                .select("content, page_start, page_end, chunk_index")
                .eq("document_id", document_id)
                .eq("course_id", course_id)
                .eq("user_id", user_id)
                .in_("id", linked_ids)
                .order("chunk_index")
                .execute()
            )
            linked_chunks = [
                row for row in (chunks_result.data or []) if row.get("content")
            ]
            if linked_chunks:
                return linked_chunks
    except Exception:
        pass

    # 2. Otherwise search matching chunks with the topic title embedding restricted to this document.
    try:
        query_embedding = gemini.embed_query(topic["title"])
        vector_text = "[" + ",".join(str(float(value)) for value in query_embedding) + "]"
        rpc_result = db.rpc(
            "match_document_chunks",
            {
                "p_query_embedding": vector_text,
                "p_user_id": user_id,
                "p_course_id": course_id,
                "p_match_count": settings.rag_top_k * 3,
                "p_min_similarity": settings.rag_min_similarity,
            },
        ).execute()
        matched_chunks = [
            row
            for row in (rpc_result.data or [])
            if str(row.get("document_id")) == str(document_id) and row.get("content")
        ]
        if matched_chunks:
            return matched_chunks
    except Exception:
        pass

    # 3. Fall back to the first chunks of the document.
    return question_repository.get_document_chunks(
        user_id,
        course_id,
        document_id,
    )


def generate_questions(
    user_id,
    course_id,
    topic_id,
    document_id,
    question_type,
    number_of_questions,
    difficulty,
    idempotency_key=None,
):
    if question_type not in SUPPORTED_TYPES:
        raise ValueError("Unsupported question type")

    replayed = reserve_idempotency_request(
        user_id=user_id,
        course_id=course_id,
        idempotency_key=idempotency_key,
        hash_payload={
            "user_id": user_id,
            "course_id": course_id,
            "topic_id": topic_id,
            "document_id": document_id,
            "question_type": question_type,
            "number_of_questions": number_of_questions,
            "difficulty": difficulty,
        },
    )
    if replayed is not None:
        return replayed

    saved_ids = []

    try:
        topic = question_repository.get_topic(
            user_id,
            course_id,
            topic_id,
        )

        if not topic:
            raise ValueError("Topic not found in this course")

        document = question_repository.get_document(
            user_id,
            course_id,
            document_id,
        )

        if not document:
            raise ValueError("Ready source document not found")

        chunks = _select_topic_material_chunks(
            user_id=user_id,
            course_id=course_id,
            topic=topic,
            document_id=document_id,
        )

        if not chunks:
            raise ValueError("Source document has no extracted text")

        material = "\n\n".join(
            f"Page {chunk.get('page_start') or 'Unknown'}:\n"
            f"{chunk['content']}"
            for chunk in chunks
        )

        material = material[:settings.mcq_context_max_chars]

        generated = generate_practice_questions(
            topic_title=topic["title"],
            question_type=question_type,
            difficulty=difficulty,
            number_of_questions=number_of_questions,
            material=material,
        )

        db = get_db()

        is_written = question_type in {"short_answer", "long_answer"}

        for question in generated:
            result = (
                db.table("generated_questions")
                .insert({
                    "user_id": user_id,
                    "course_id": course_id,
                    "topic_id": topic_id,
                    "source_document_id": document_id,
                    "question_text": question["question_text"],
                    "explanation": question["explanation"],
                    "difficulty": difficulty,
                    "question_type": question_type,
                    "expected_answer": (
                        question.get("expected_answer") if is_written else None
                    ),
                    "answer_rubric": (
                        question.get("answer_rubric") if is_written else None
                    ),
                    "max_marks": _resolve_max_marks(question_type, question),
                    "generation_model": settings.gemini_chat_model,
                    "status": "active",
                })
                .select("id")
                .single()
                .execute()
            )

            question_id = result.data["id"]
            saved_ids.append(question_id)

            options = question.get("options") or []

            if options:
                option_rows = []

                for index, option in enumerate(options, start=1):
                    option_rows.append({
                        "question_id": question_id,
                        "option_text": option["option_text"],
                        "option_order": index,
                        "is_correct": option["is_correct"],
                    })

                db.table("question_options").insert(option_rows).execute()

        response = {
            "topic_id": topic_id,
            "document_id": document_id,
            "question_type": question_type,
            "difficulty": difficulty,
            "requested_count": number_of_questions,
            "generated_count": len(saved_ids),
            "question_ids": saved_ids,
        }

        complete_idempotency_request(
            user_id=user_id,
            course_id=course_id,
            idempotency_key=idempotency_key,
            response=response,
        )

        return response
    except Exception:
        if saved_ids:
            try:
                question_repository.delete_generated_questions(
                    user_id,
                    course_id,
                    saved_ids,
                )
            except Exception:
                pass
        complete_idempotency_request(
            user_id=user_id,
            course_id=course_id,
            idempotency_key=idempotency_key,
            failed=True,
        )
        raise


def start_practice(
    user_id,
    course_id,
    topic_id,
    question_ids,
):
    if not question_ids:
        raise ValueError("Select at least one question")

    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Duplicate questions are not allowed")

    if len(question_ids) > 50:
        raise ValueError("A session cannot exceed 50 questions")

    db_questions = []

    for question_id in question_ids:
        question = practice_repository.get_question(
            question_id,
            user_id,
            course_id,
        )

        if not question:
            raise ValueError("A selected question is unavailable")

        if topic_id and question.get("topic_id") != topic_id:
            raise ValueError("A question does not belong to this topic")

        db_questions.append(question)

    session = practice_repository.create_session(
        user_id,
        course_id,
        topic_id,
        len(db_questions),
    )

    rows = []

    for index, question in enumerate(db_questions, start=1):
        rows.append({
            "session_id": session["id"],
            "question_id": question["id"],
            "user_id": user_id,
            "question_order": index,
        })

    db = get_db()
    db.table("practice_session_questions").insert(rows).execute()

    result_questions = []

    for question in db_questions:
        options_result = (
            db.table("question_options")
            .select("id, option_text, option_order")
            .eq("question_id", question["id"])
            .order("option_order")
            .execute()
        )

        # Do not expose correct answers or written model answers
        # before the student submits a response.
        result_questions.append({
            "id": question["id"],
            "question_text": question["question_text"],
            "question_type": question.get("question_type") or "mcq",
            "difficulty": question["difficulty"],
            "max_marks": question.get("max_marks"),
            "options": options_result.data or [],
        })

    return {
        "session_id": session["id"],
        "total_questions": len(result_questions),
        "questions": result_questions,
    }


def submit_answer(
    user_id,
    course_id,
    session_id,
    question_id,
    selected_option_id=None,
    response_text=None,
    response_time_seconds=None,
):
    session = practice_repository.get_session(
        session_id,
        user_id,
        course_id,
    )

    if not session:
        raise ValueError("Practice session not found")

    if session["status"] != "in_progress":
        raise ValueError("Practice session is not active")

    db = get_db()

    assigned = (
        db.table("practice_session_questions")
        .select("id")
        .eq("session_id", session_id)
        .eq("question_id", question_id)
        .eq("user_id", user_id)
        .maybe_single()
        .execute()
    )

    if not data_of(assigned):
        raise ValueError("Question does not belong to this session")

    if practice_repository.has_attempt(session_id, question_id):
        raise ValueError("This question has already been answered")

    question = practice_repository.get_question(
        question_id,
        user_id,
        course_id,
    )

    if not question:
        raise ValueError("Question not found")

    question_type = question.get("question_type") or "mcq"

    if question_type in {"mcq", "true_false"}:
        if not selected_option_id:
            raise ValueError("Select an answer option")

        if response_text and response_text.strip():
            raise ValueError(
                "Do not send written text for an objective question"
            )

        option = practice_repository.get_option(
            selected_option_id,
            question_id,
        )

        if not option:
            raise ValueError(
                "Selected option does not belong to this question"
            )

        is_correct = bool(option["is_correct"])
        grading_status = "graded"
        correct_option = (
            option
            if is_correct
            else practice_repository.get_correct_option(question_id)
        )

        saved_response = option["option_text"]

    elif question_type in {"short_answer", "long_answer"}:
        if selected_option_id:
            raise ValueError(
                "Written questions do not accept option IDs"
            )

        if not response_text or not response_text.strip():
            raise ValueError("Write an answer before submitting")

        is_correct = None
        grading_status = "pending_review"
        correct_option = None
        saved_response = response_text.strip()

    else:
        raise ValueError("Unsupported question type")

    attempt_result = (
        db.table("practice_attempts")
        .insert({
            "session_id": session_id,
            "question_id": question_id,
            "selected_option_id": selected_option_id,
            "user_id": user_id,
            "is_correct": is_correct,
            "response_text": saved_response,
            "grading_status": grading_status,
            "response_time_seconds": response_time_seconds,
        })
        .select("*")
        .single()
        .execute()
    )

    attempt = attempt_result.data

    # Refresh topic progress after the attempt is inserted.
    if question.get("topic_id"):
        practice_repository.refresh_topic_progress(
            user_id,
            course_id,
            question["topic_id"],
        )

    attempts = practice_repository.get_session_attempts(
        session_id,
        user_id,
    )

    total_answered = len(attempts)

    graded_attempts = [
        item
        for item in attempts
        if item.get("is_correct") is not None
    ]

    correct_count = sum(
        1 for item in graded_attempts if item["is_correct"]
    )

    accuracy = round(
        (correct_count / len(graded_attempts)) * 100,
        2,
    ) if graded_attempts else None

    completed = total_answered >= session["total_questions"]

    practice_repository.update_session(
        session_id,
        {
            "correct_answers": correct_count,
            "accuracy_percentage": accuracy,
            "status": "completed" if completed else "in_progress",
            "completed_at": (
                attempt["answered_at"] if completed else None
            ),
        },
    )

    result = {
        "attempt_id": attempt["id"],
        "question_type": question_type,
        "grading_status": grading_status,
        "is_correct": is_correct,
        "progress": {
            "answered": total_answered,
            "total": session["total_questions"],
            "graded_answers": len(graded_attempts),
            "correct": correct_count,
            "accuracy_percentage": accuracy,
            "completed": completed,
        },
    }

    if question_type in {"mcq", "true_false"}:
        result["correct_option"] = (
            {
                "id": correct_option["id"],
                "option_text": correct_option["option_text"],
            }
            if correct_option else None
        )

        result["explanation"] = question["explanation"]

    else:
        # Show the model answer and rubric only after submission.
        result["response_text"] = saved_response
        result["expected_answer"] = question.get("expected_answer")
        result["answer_rubric"] = question.get("answer_rubric")
        result["max_marks"] = question.get("max_marks")
        result["message"] = (
            "Your written answer has been saved and is awaiting review."
        )

    return result
