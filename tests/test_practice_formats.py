import json
from types import SimpleNamespace

import pytest

from app.ai import question_formats_generator as qfg
from app.services import practice_formats_service
from tests.conftest import COURSE, DOC, TOPIC, USER, new_id


def _fake_gemini_client(monkeypatch, responses):
    """Patch get_gemini_client() with a fake returning queued raw responses."""
    queue = list(responses)
    calls = []

    class FakeModels:
        def generate_content(self, *, model, contents, config=None):
            calls.append({
                "model": model,
                "contents": contents,
                "config": config,
            })
            if not queue:
                raise AssertionError("Unexpected extra Gemini call")
            next_item = queue.pop(0)
            if isinstance(next_item, Exception):
                raise next_item
            return SimpleNamespace(text=next_item)

    fake_client = SimpleNamespace(models=FakeModels())
    monkeypatch.setattr("app.ai.gemini.get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(qfg, "get_gemini_client", lambda: fake_client)
    return calls


def _payload_for(question_type: str, count: int) -> str:
    questions = []
    for idx in range(count):
        if question_type == "mcq":
            questions.append({
                "question_text": f"MCQ question {idx + 1}?",
                "explanation": f"MCQ explanation {idx + 1}.",
                "options": [
                    {"option_text": "Choice A", "is_correct": True},
                    {"option_text": "Choice B", "is_correct": False},
                    {"option_text": "Choice C", "is_correct": False},
                    {"option_text": "Choice D", "is_correct": False},
                ],
                "expected_answer": None,
                "answer_rubric": None,
                "max_marks": None,
            })
        elif question_type == "true_false":
            questions.append({
                "question_text": f"Binary trees are always balanced ({idx + 1}).",
                "explanation": f"True/false explanation {idx + 1}.",
                "options": [
                    {"option_text": "True", "is_correct": False},
                    {"option_text": "False", "is_correct": True},
                ],
                "expected_answer": None,
                "answer_rubric": None,
                "max_marks": None,
            })
        elif question_type == "short_answer":
            questions.append({
                "question_text": f"Define a binary search tree ({idx + 1}).",
                "explanation": f"Short answer explanation {idx + 1}.",
                "options": [],
                "expected_answer": "Left subtree keys are smaller; right subtree keys are larger.",
                "answer_rubric": "2 marks for left ordering, 2 marks for right ordering.",
                "max_marks": 4,
            })
        else:
            questions.append({
                "question_text": f"Compare BST traversal orders ({idx + 1}).",
                "explanation": f"Long answer explanation {idx + 1}.",
                "options": [],
                "expected_answer": "Inorder visits left-root-right producing sorted keys; preorder root-left-right; postorder left-right-root.",
                "answer_rubric": "3 marks each for inorder, preorder, postorder; 1 mark for sorted property.",
                "max_marks": 10,
            })

    return json.dumps({"questions": questions})


@pytest.mark.parametrize(
    ("question_type", "count", "expected_tokens", "expected_option_count"),
    [
        ("mcq", 3, 1350, 4),
        ("true_false", 2, 900, 2),
        ("short_answer", 2, 1200, 0),
        ("long_answer", 2, 2200, 0),
    ],
)
def test_generate_all_four_question_types(
    api,
    db,
    world,
    monkeypatch,
    question_type,
    count,
    expected_tokens,
    expected_option_count,
):
    calls = _fake_gemini_client(monkeypatch, [_payload_for(question_type, count)])

    res = api.post(
        f"/internal/courses/{COURSE}/practice/formats/generate",
        json={
            "user_id": USER,
            "topic_id": TOPIC,
            "document_id": DOC,
            "question_type": question_type,
            "number_of_questions": count,
            "difficulty": "medium",
        },
    )

    assert res.status_code == 200
    body = res.json()
    assert body["requested_count"] == count
    assert body["generated_count"] == count
    assert len(body["question_ids"]) == count

    assert len(calls) == 1
    assert calls[0]["config"].max_output_tokens == expected_tokens

    saved_questions = db.rows("generated_questions")
    assert len(saved_questions) == count
    assert all(row["question_type"] == question_type for row in saved_questions)

    saved_options = db.rows("question_options")
    assert len(saved_options) == count * expected_option_count

    if question_type in ("short_answer", "long_answer"):
        for row in saved_questions:
            assert row["expected_answer"]
            assert row["answer_rubric"]
            assert isinstance(row["max_marks"], int)
            assert row["max_marks"] > 0
    else:
        for row in saved_questions:
            assert row["expected_answer"] is None
            assert row["answer_rubric"] is None
            assert row["max_marks"] == 1


def test_compute_max_output_tokens_caps_at_model_limit():
    assert qfg.compute_max_output_tokens("long_answer", 100) == qfg.MODEL_MAX_OUTPUT_TOKENS


def test_wrong_count_then_retry_succeeds(api, db, world, monkeypatch):
    first_attempt = _payload_for("mcq", 1)
    second_attempt = _payload_for("mcq", 3)
    calls = _fake_gemini_client(monkeypatch, [first_attempt, second_attempt])

    res = api.post(
        f"/internal/courses/{COURSE}/practice/formats/generate",
        json={
            "user_id": USER,
            "topic_id": TOPIC,
            "document_id": DOC,
            "question_type": "mcq",
            "number_of_questions": 3,
            "difficulty": "medium",
        },
    )

    assert res.status_code == 200
    body = res.json()
    assert len(calls) == 2
    assert body["requested_count"] == 3
    assert body["generated_count"] == 3
    assert len(db.rows("generated_questions")) == 3


def test_retry_accepts_partial_valid_questions_when_second_attempt_has_at_least_one(
    api, db, world, monkeypatch
):
    bad_json = "{not valid json"
    partial_second = _payload_for("short_answer", 2)
    calls = _fake_gemini_client(monkeypatch, [bad_json, partial_second])

    res = api.post(
        f"/internal/courses/{COURSE}/practice/formats/generate",
        json={
            "user_id": USER,
            "topic_id": TOPIC,
            "document_id": DOC,
            "question_type": "short_answer",
            "number_of_questions": 4,
            "difficulty": "hard",
        },
    )

    assert res.status_code == 200
    body = res.json()
    assert len(calls) == 2
    assert body["requested_count"] == 4
    assert body["generated_count"] == 2
    assert len(body["question_ids"]) == 2


def test_invalid_true_false_options_rejected_with_502(api, db, world, monkeypatch):
    bad_tf = json.dumps({
        "questions": [
            {
                "question_text": "Is a BST always balanced?",
                "explanation": "No, skewed insertions create an unbalanced tree.",
                "options": [
                    {"option_text": "Yes", "is_correct": False},
                    {"option_text": "No", "is_correct": True},
                ],
            }
        ]
    })
    two_true = json.dumps({
        "questions": [
            {
                "question_text": "Is a BST ordered?",
                "explanation": "Yes, left <= root < right.",
                "options": [
                    {"option_text": "True", "is_correct": True},
                    {"option_text": "False", "is_correct": True},
                ],
            }
        ]
    })

    calls = _fake_gemini_client(monkeypatch, [bad_tf, two_true])

    res = api.post(
        f"/internal/courses/{COURSE}/practice/formats/generate",
        json={
            "user_id": USER,
            "topic_id": TOPIC,
            "document_id": DOC,
            "question_type": "true_false",
            "number_of_questions": 1,
            "difficulty": "easy",
        },
    )

    assert len(calls) == 2
    assert res.status_code == 502
    assert res.json()["detail"] == "The AI model did not return a usable response. Please try again."
    assert db.rows("generated_questions") == []


def test_invalid_true_false_options_raises_value_error_directly(monkeypatch):
    bad_tf = json.dumps({
        "questions": [
            {
                "question_text": "Only one option",
                "explanation": "Missing False option.",
                "options": [
                    {"option_text": "True", "is_correct": True},
                ],
            }
        ]
    })
    _fake_gemini_client(monkeypatch, [bad_tf, bad_tf])

    with pytest.raises(ValueError):
        qfg.generate_practice_questions(
            topic_title="Binary Trees",
            question_type="true_false",
            difficulty="easy",
            number_of_questions=1,
            material="Binary trees material.",
        )


def test_rollback_cleans_saved_questions_on_insert_failure(
    api, db, world, monkeypatch
):
    _fake_gemini_client(monkeypatch, [_payload_for("mcq", 2)])

    original_table = db.table
    option_insert_calls = 0

    def failing_table(name):
        tbl = original_table(name)
        if name == "question_options":
            orig_insert = tbl.insert

            def insert_with_second_failure(payload):
                nonlocal option_insert_calls
                option_insert_calls += 1
                if option_insert_calls == 2:
                    raise RuntimeError("simulated question_options insert failure")
                return orig_insert(payload)

            tbl.insert = insert_with_second_failure
        return tbl

    monkeypatch.setattr(db, "table", failing_table)

    res = api.post(
        f"/internal/courses/{COURSE}/practice/formats/generate",
        json={
            "user_id": USER,
            "topic_id": TOPIC,
            "document_id": DOC,
            "question_type": "mcq",
            "number_of_questions": 2,
            "difficulty": "medium",
        },
    )

    assert res.status_code == 500
    assert res.json()["detail"] == "Question generation failed"
    assert db.rows("generated_questions") == []


def test_material_selection_prefers_topic_chunk_links_then_rpc(
    api, db, world, monkeypatch
):
    chunks = db.rows("document_chunks")
    targeted_chunk = chunks[2]
    db.seed("topic_chunk_links", {
        "user_id": USER,
        "course_id": COURSE,
        "topic_id": TOPIC,
        "document_id": DOC,
        "chunk_id": targeted_chunk["id"],
        "method": "embedding",
        "similarity": 0.91,
    })

    calls = _fake_gemini_client(monkeypatch, [_payload_for("short_answer", 1)])
    res = api.post(
        f"/internal/courses/{COURSE}/practice/formats/generate",
        json={
            "user_id": USER,
            "topic_id": TOPIC,
            "document_id": DOC,
            "question_type": "short_answer",
            "number_of_questions": 1,
            "difficulty": "medium",
        },
    )

    assert res.status_code == 200
    prompt = calls[0]["contents"]
    assert "Chunk 2 about binary trees." in prompt
    assert "Chunk 0 about binary trees." not in prompt

    # Remove topic_chunk_links and verify RPC fallback restricts to the requested document
    db.tables["topic_chunk_links"].clear()
    monkeypatch.setattr("app.ai.gemini.embed_query", lambda _title: [0.25, 0.75])
    db.rpc_handlers["match_document_chunks"] = lambda _params: [
        {"document_id": "other-doc", "content": "Wrong document content", "page_start": 9, "page_end": 9},
        {"document_id": DOC, "content": "Matched semantic chunk for BST", "page_start": 4, "page_end": 4},
    ]

    rpc_calls = _fake_gemini_client(monkeypatch, [_payload_for("short_answer", 1)])
    res2 = api.post(
        f"/internal/courses/{COURSE}/practice/formats/generate",
        json={
            "user_id": USER,
            "topic_id": TOPIC,
            "document_id": DOC,
            "question_type": "short_answer",
            "number_of_questions": 1,
            "difficulty": "medium",
        },
    )

    assert res2.status_code == 200
    rpc_prompt = rpc_calls[0]["contents"]
    assert "Matched semantic chunk for BST" in rpc_prompt
    assert "Wrong document content" not in rpc_prompt
    assert practice_formats_service.SUPPORTED_TYPES == {"mcq", "true_false", "short_answer", "long_answer"}


def test_format_generation_idempotency_replay_conflict_and_mismatch(
    api, db, world, monkeypatch
):
    calls = _fake_gemini_client(monkeypatch, [_payload_for("short_answer", 2)])
    key = new_id()
    body = {
        "user_id": USER,
        "topic_id": TOPIC,
        "document_id": DOC,
        "idempotency_key": key,
        "question_type": "short_answer",
        "number_of_questions": 2,
        "difficulty": "medium",
    }

    first = api.post(f"/internal/courses/{COURSE}/practice/formats/generate", json=body)
    replay = api.post(f"/internal/courses/{COURSE}/practice/formats/generate", json=body)

    assert first.status_code == 200
    assert replay.status_code == 200
    assert replay.json() == first.json()
    assert len(calls) == 1
    assert len(db.rows("generated_questions")) == 2

    different = api.post(
        f"/internal/courses/{COURSE}/practice/formats/generate",
        json={**body, "question_type": "long_answer"},
    )
    assert different.status_code == 400
    assert "different request" in different.json()["detail"]

    db.rows("ai_idempotency_requests")[0].update(status="processing", response=None)
    conflict = api.post(f"/internal/courses/{COURSE}/practice/formats/generate", json=body)
    assert conflict.status_code == 409
    assert "already processing" in conflict.json()["detail"]


def test_submit_answer_grades_mcq_and_true_false(api, db, world, monkeypatch):
    _fake_gemini_client(
        monkeypatch,
        [_payload_for("mcq", 1), _payload_for("true_false", 1)],
    )

    gen_mcq = api.post(
        f"/internal/courses/{COURSE}/practice/formats/generate",
        json={
            "user_id": USER,
            "topic_id": TOPIC,
            "document_id": DOC,
            "question_type": "mcq",
            "number_of_questions": 1,
            "difficulty": "medium",
        },
    )
    gen_tf = api.post(
        f"/internal/courses/{COURSE}/practice/formats/generate",
        json={
            "user_id": USER,
            "topic_id": TOPIC,
            "document_id": DOC,
            "question_type": "true_false",
            "number_of_questions": 1,
            "difficulty": "easy",
        },
    )
    mcq_id = gen_mcq.json()["question_ids"][0]
    tf_id = gen_tf.json()["question_ids"][0]

    session_res = api.post(
        f"/internal/courses/{COURSE}/practice/formats/sessions",
        json={"user_id": USER, "topic_id": TOPIC, "question_ids": [mcq_id, tf_id]},
    )
    assert session_res.status_code == 200
    session_id = session_res.json()["session_id"]

    mcq_options = [
        o for o in db.rows("question_options") if str(o["question_id"]) == mcq_id
    ]
    tf_options = [
        o for o in db.rows("question_options") if str(o["question_id"]) == tf_id
    ]
    mcq_correct_opt = next(o for o in mcq_options if o["is_correct"])
    tf_wrong_opt = next(o for o in tf_options if not o["is_correct"])
    tf_correct_opt = next(o for o in tf_options if o["is_correct"])

    sub_mcq = api.post(
        f"/internal/courses/{COURSE}/practice/formats/sessions/{session_id}/attempts",
        json={
            "user_id": USER,
            "question_id": mcq_id,
            "selected_option_id": mcq_correct_opt["id"],
            "response_time_seconds": 12,
        },
    )
    assert sub_mcq.status_code == 200
    mcq_body = sub_mcq.json()
    assert mcq_body["question_type"] == "mcq"
    assert mcq_body["grading_status"] == "graded"
    assert mcq_body["is_correct"] is True
    assert mcq_body["correct_option"]["id"] == mcq_correct_opt["id"]
    assert mcq_body["explanation"]
    assert mcq_body["progress"]["completed"] is False

    sub_tf = api.post(
        f"/internal/courses/{COURSE}/practice/formats/sessions/{session_id}/attempts",
        json={
            "user_id": USER,
            "question_id": tf_id,
            "selected_option_id": tf_wrong_opt["id"],
            "response_time_seconds": 8,
        },
    )
    assert sub_tf.status_code == 200
    tf_body = sub_tf.json()
    assert tf_body["question_type"] == "true_false"
    assert tf_body["grading_status"] == "graded"
    assert tf_body["is_correct"] is False
    assert tf_body["correct_option"]["id"] == tf_correct_opt["id"]
    assert tf_body["explanation"]
    assert tf_body["progress"]["completed"] is True
    assert tf_body["progress"]["accuracy_percentage"] == 50.0


def test_submit_answer_saves_written_pending_review_and_rejects_invalid_submissions(
    api, db, world, monkeypatch
):
    _fake_gemini_client(
        monkeypatch,
        [_payload_for("short_answer", 1), _payload_for("long_answer", 1)],
    )

    gen_short = api.post(
        f"/internal/courses/{COURSE}/practice/formats/generate",
        json={
            "user_id": USER,
            "topic_id": TOPIC,
            "document_id": DOC,
            "question_type": "short_answer",
            "number_of_questions": 1,
            "difficulty": "medium",
        },
    )
    gen_long = api.post(
        f"/internal/courses/{COURSE}/practice/formats/generate",
        json={
            "user_id": USER,
            "topic_id": TOPIC,
            "document_id": DOC,
            "question_type": "long_answer",
            "number_of_questions": 1,
            "difficulty": "hard",
        },
    )
    short_id = gen_short.json()["question_ids"][0]
    long_id = gen_long.json()["question_ids"][0]

    session_res = api.post(
        f"/internal/courses/{COURSE}/practice/formats/sessions",
        json={"user_id": USER, "topic_id": TOPIC, "question_ids": [short_id, long_id]},
    )
    assert session_res.status_code == 200
    session_id = session_res.json()["session_id"]

    # Reject selected_option_id on a written question
    option_on_written = api.post(
        f"/internal/courses/{COURSE}/practice/formats/sessions/{session_id}/attempts",
        json={
            "user_id": USER,
            "question_id": short_id,
            "selected_option_id": new_id(),
        },
    )
    assert option_on_written.status_code == 400
    assert "do not accept option IDs" in option_on_written.json()["detail"]

    sub_short = api.post(
        f"/internal/courses/{COURSE}/practice/formats/sessions/{session_id}/attempts",
        json={
            "user_id": USER,
            "question_id": short_id,
            "response_text": "Left children are smaller and right children are larger.",
            "response_time_seconds": 25,
        },
    )
    assert sub_short.status_code == 200
    short_body = sub_short.json()
    assert short_body["question_type"] == "short_answer"
    assert short_body["grading_status"] == "pending_review"
    assert short_body["is_correct"] is None
    assert short_body["expected_answer"]
    assert short_body["answer_rubric"]
    assert short_body["max_marks"] == 4

    # Reject a second answer to the same question
    duplicate_answer = api.post(
        f"/internal/courses/{COURSE}/practice/formats/sessions/{session_id}/attempts",
        json={
            "user_id": USER,
            "question_id": short_id,
            "response_text": "Trying to answer again",
        },
    )
    assert duplicate_answer.status_code == 400
    assert "already been answered" in duplicate_answer.json()["detail"]

    sub_long = api.post(
        f"/internal/courses/{COURSE}/practice/formats/sessions/{session_id}/attempts",
        json={
            "user_id": USER,
            "question_id": long_id,
            "response_text": "Inorder visits left-root-right; preorder visits root-left-right; postorder visits left-right-root.",
            "response_time_seconds": 60,
        },
    )
    assert sub_long.status_code == 200
    long_body = sub_long.json()
    assert long_body["question_type"] == "long_answer"
    assert long_body["grading_status"] == "pending_review"
    assert long_body["is_correct"] is None
    assert long_body["expected_answer"]
    assert long_body["answer_rubric"]
    assert long_body["max_marks"] == 10
    assert long_body["progress"]["completed"] is True

    attempts = db.rows("practice_attempts")
    assert len(attempts) == 2
    assert all(a["grading_status"] == "pending_review" for a in attempts)


def test_true_false_without_max_marks_inserts_one(api, db, world, monkeypatch):
    tf_no_marks = json.dumps({
        "questions": [
            {
                "question_text": "Every binary tree is a binary search tree.",
                "explanation": "A binary tree does not enforce ordering.",
                "options": [
                    {"option_text": "True", "is_correct": False},
                    {"option_text": "False", "is_correct": True},
                ],
            }
        ]
    })
    _fake_gemini_client(monkeypatch, [tf_no_marks])

    inserted_payloads = []
    original_table = db.table

    def spying_table(name):
        tbl = original_table(name)
        if name == "generated_questions":
            orig_insert = tbl.insert

            def record_insert(payload):
                inserted_payloads.append(dict(payload))
                return orig_insert(payload)

            tbl.insert = record_insert
        return tbl

    monkeypatch.setattr(db, "table", spying_table)

    res = api.post(
        f"/internal/courses/{COURSE}/practice/formats/generate",
        json={
            "user_id": USER,
            "topic_id": TOPIC,
            "document_id": DOC,
            "question_type": "true_false",
            "number_of_questions": 1,
            "difficulty": "easy",
        },
    )

    assert res.status_code == 200
    assert res.json()["generated_count"] == 1
    assert len(inserted_payloads) == 1
    assert inserted_payloads[0]["max_marks"] == 1
    assert inserted_payloads[0]["expected_answer"] is None
    assert inserted_payloads[0]["answer_rubric"] is None

    saved = db.rows("generated_questions")
    assert len(saved) == 1
    assert saved[0]["max_marks"] == 1


def test_mcq_with_null_max_marks_inserts_one(api, db, world, monkeypatch):
    mcq_null_marks = json.dumps({
        "questions": [
            {
                "question_text": "What is the time complexity of BST search on average?",
                "explanation": "Balanced BST height is O(log n).",
                "options": [
                    {"option_text": "O(log n)", "is_correct": True},
                    {"option_text": "O(1)", "is_correct": False},
                    {"option_text": "O(n^2)", "is_correct": False},
                    {"option_text": "O(2^n)", "is_correct": False},
                ],
                "expected_answer": None,
                "answer_rubric": None,
                "max_marks": None,
            }
        ]
    })
    calls = _fake_gemini_client(monkeypatch, [mcq_null_marks])

    inserted_payloads = []
    original_table = db.table

    def spying_table(name):
        tbl = original_table(name)
        if name == "generated_questions":
            orig_insert = tbl.insert

            def record_insert(payload):
                inserted_payloads.append(dict(payload))
                return orig_insert(payload)

            tbl.insert = record_insert
        return tbl

    monkeypatch.setattr(db, "table", spying_table)

    res = api.post(
        f"/internal/courses/{COURSE}/practice/formats/generate",
        json={
            "user_id": USER,
            "topic_id": TOPIC,
            "document_id": DOC,
            "question_type": "mcq",
            "number_of_questions": 1,
            "difficulty": "medium",
        },
    )

    assert res.status_code == 200
    assert len(inserted_payloads) == 1
    assert inserted_payloads[0]["max_marks"] == 1
    assert db.rows("generated_questions")[0]["max_marks"] == 1
    assert '"max_marks": null' not in calls[0]["contents"]
    assert '"max_marks": 1' in calls[0]["contents"]


def test_short_answer_with_positive_max_marks_preserves_value(api, db, world, monkeypatch):
    short_five = json.dumps({
        "questions": [
            {
                "question_text": "Explain BST insertion.",
                "explanation": "Compare with root and recurse left or right.",
                "options": [],
                "expected_answer": "Walk down left/right based on key comparison until reaching None.",
                "answer_rubric": "3 marks for comparison logic, 2 marks for leaf placement.",
                "max_marks": 5,
            }
        ]
    })
    _fake_gemini_client(monkeypatch, [short_five])

    res = api.post(
        f"/internal/courses/{COURSE}/practice/formats/generate",
        json={
            "user_id": USER,
            "topic_id": TOPIC,
            "document_id": DOC,
            "question_type": "short_answer",
            "number_of_questions": 1,
            "difficulty": "medium",
        },
    )

    assert res.status_code == 200
    saved = db.rows("generated_questions")
    assert len(saved) == 1
    assert saved[0]["max_marks"] == 5


@pytest.mark.parametrize("bad_marks", [0, -3, True, "5", None])
def test_short_answer_with_invalid_max_marks_raises_value_error(monkeypatch, bad_marks):
    bad_short = json.dumps({
        "questions": [
            {
                "question_text": "Explain BST deletion.",
                "explanation": "Handle 0, 1, or 2 children.",
                "options": [],
                "expected_answer": "Replace with inorder successor when node has two children.",
                "answer_rubric": "Covers all 3 deletion cases.",
                "max_marks": bad_marks,
            }
        ]
    })
    _fake_gemini_client(monkeypatch, [bad_short, bad_short])

    with pytest.raises(ValueError, match="max_marks"):
        qfg.generate_practice_questions(
            topic_title="Binary Trees",
            question_type="short_answer",
            difficulty="medium",
            number_of_questions=1,
            material="Binary trees material.",
        )


def test_resolve_max_marks_helper_guards():
    assert practice_formats_service._resolve_max_marks("mcq", {"max_marks": None}) == 1
    assert practice_formats_service._resolve_max_marks("true_false", {"max_marks": 10}) == 1
    assert practice_formats_service._resolve_max_marks("short_answer", {"max_marks": 5}) == 5
    assert practice_formats_service._resolve_max_marks("long_answer", {"max_marks": 7.5}) == 7.5
    assert practice_formats_service._resolve_max_marks("short_answer", {"max_marks": True}) == 1
    assert practice_formats_service._resolve_max_marks("short_answer", {"max_marks": 0}) == 1
    assert practice_formats_service._resolve_max_marks("short_answer", {"max_marks": -2}) == 1
    assert practice_formats_service._resolve_max_marks("short_answer", {}) == 1


def test_unexpected_supabase_error_logs_details_and_returns_generic_500(
    api, db, world, monkeypatch, caplog
):
    class FakeAPIError(Exception):
        def __init__(self):
            super().__init__("null value in column max_marks")
            self.code = "23502"
            self.message = 'null value in column "max_marks" violates not-null constraint'
            self.details = "Failing row contains (..., null)"

    _fake_gemini_client(monkeypatch, [_payload_for("short_answer", 1)])
    original_table = db.table

    def failing_table(name):
        tbl = original_table(name)
        if name == "generated_questions":
            def raise_api_error(_payload):
                raise FakeAPIError()
            tbl.insert = raise_api_error
        return tbl

    monkeypatch.setattr(db, "table", failing_table)

    with caplog.at_level("ERROR"):
        res = api.post(
            f"/internal/courses/{COURSE}/practice/formats/generate",
            json={
                "user_id": USER,
                "topic_id": TOPIC,
                "document_id": DOC,
                "question_type": "short_answer",
                "number_of_questions": 1,
                "difficulty": "medium",
            },
        )

    assert res.status_code == 500
    assert res.json()["detail"] == "Question generation failed"
    assert "23502" not in res.text
    assert any("23502" in rec.message and "Failing row" in rec.message for rec in caplog.records)


def test_worker_retries_transient_network_errors_with_exponential_backoff(monkeypatch, caplog):
    import httpx
    from app import worker

    attempts = {"startup": 0, "claim": 0}
    sleeps = []

    def fake_recover():
        attempts["startup"] += 1
        if attempts["startup"] <= 3:
            raise httpx.ConnectError("[Errno 11001] getaddrinfo failed")

    def fake_claim(_worker_id):
        attempts["claim"] += 1
        if attempts["claim"] <= 2:
            raise httpx.TimeoutException("timed out")
        worker.running = False
        return None

    monkeypatch.setattr(worker.processing_service, "recover_stale_jobs", fake_recover)
    monkeypatch.setattr(worker.job_repository, "claim_next", fake_claim)
    monkeypatch.setattr(worker, "update_worker_heartbeat", lambda _wid: None)
    monkeypatch.setattr(worker.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(worker.signal, "signal", lambda *_args: None)
    monkeypatch.setattr(worker, "running", True)

    with caplog.at_level("WARNING"):
        worker.main()

    assert attempts["startup"] == 4
    assert attempts["claim"] == 3
    assert sleeps == [3.0, 6.0, 12.0, 3.0, 6.0, worker.settings.worker_poll_seconds]
    assert any("getaddrinfo failed" in rec.message for rec in caplog.records)
    assert any("timed out" in rec.message for rec in caplog.records)
