import json

from google.genai import types

from app.ai import gemini
from app.ai.gemini import get_gemini_client
from app.core.config import settings

_DEFAULT_GET_GEMINI_CLIENT = get_gemini_client

SUPPORTED_TYPES = {
    "mcq",
    "true_false",
    "short_answer",
    "long_answer",
}

TOKENS_PER_QUESTION = {
    "mcq": 450,
    "true_false": 450,
    "short_answer": 600,
    "long_answer": 1100,
}

# Gemini 2.5 Flash maximum output token cap
MODEL_MAX_OUTPUT_TOKENS = 65536


class GeminiGenerationError(ValueError):
    """Raised when Gemini fails or returns unusable/invalid format-question output."""


def _get_client():
    if get_gemini_client is not _DEFAULT_GET_GEMINI_CLIENT:
        return get_gemini_client()
    return gemini.get_gemini_client()


def compute_max_output_tokens(question_type: str, number_of_questions: int) -> int:
    per_question = TOKENS_PER_QUESTION.get(question_type, 450)
    return max(per_question, min(per_question * number_of_questions, MODEL_MAX_OUTPUT_TOKENS))


def _strip_code_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _validate_question(question: dict, question_type: str) -> None:
    if not isinstance(question, dict):
        raise ValueError("Question entry must be a JSON object")

    if not question.get("question_text"):
        raise ValueError("Question text is missing")

    if not question.get("explanation"):
        raise ValueError("Question explanation is missing")

    options = question.get("options") or []
    if not isinstance(options, list):
        raise ValueError("Question options must be a list")

    if question_type == "mcq":
        if len(options) != 4:
            raise ValueError("Each MCQ must have four options")

        if sum(bool(isinstance(option, dict) and option.get("is_correct")) for option in options) != 1:
            raise ValueError("Each MCQ must have exactly one correct option")

    elif question_type == "true_false":
        if len(options) != 2:
            raise ValueError("True/false questions must have two options")

        option_texts = {
            str(option.get("option_text", "")).strip().lower()
            for option in options
            if isinstance(option, dict)
        }

        if option_texts != {"true", "false"}:
            raise ValueError("True/false options must be True and False")

        if sum(bool(isinstance(option, dict) and option.get("is_correct")) for option in options) != 1:
            raise ValueError("Exactly one true/false option must be correct")

    else:
        if options:
            raise ValueError("Written questions must not contain options")

        if not question.get("expected_answer"):
            raise ValueError("Written question expected answer is missing")

        if not question.get("answer_rubric"):
            raise ValueError("Written question marking rubric is missing")

        if not isinstance(question.get("max_marks"), (int, float)) or isinstance(question.get("max_marks"), bool):
            raise ValueError("Written question max_marks must be numeric")

        if question["max_marks"] <= 0:
            raise ValueError("Written question max_marks must be positive")

    for option in options:
        if not isinstance(option, dict) or not option.get("option_text"):
            raise ValueError("An option is empty")


def _extract_valid_questions(raw_text: str | None, question_type: str) -> tuple[list[dict], str | None]:
    if not raw_text or not str(raw_text).strip():
        return [], "Gemini returned an empty response"

    try:
        cleaned = _strip_code_fences(str(raw_text))
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return [], f"Gemini returned invalid JSON: {exc.msg}"

    if not isinstance(data, dict):
        return [], "Gemini response JSON must be an object"

    raw_questions = data.get("questions")
    if not isinstance(raw_questions, list):
        return [], "Gemini response JSON is missing a 'questions' list"

    valid: list[dict] = []
    first_error: str | None = None

    for item in raw_questions:
        try:
            _validate_question(item, question_type)
            if question_type in {"mcq", "true_false"}:
                item = {**item, "max_marks": 1}
            valid.append(item)
        except ValueError as exc:
            if first_error is None:
                first_error = str(exc)

    return valid, first_error


def generate_practice_questions(
    topic_title,
    question_type,
    difficulty,
    number_of_questions,
    material,
):
    if question_type not in SUPPORTED_TYPES:
        raise ValueError("Unsupported question type")

    if question_type == "mcq":
        format_instructions = """
Each question must contain exactly four options.
Only one option must be correct.
Each option must contain:
- option_text
- is_correct
"""

    elif question_type == "true_false":
        format_instructions = """
Each question must be a statement that can be judged true or false.
Provide exactly two options:
- True
- False
Exactly one option must be correct.
Each option must contain:
- option_text
- is_correct
"""

    elif question_type == "short_answer":
        format_instructions = """
Create short-answer questions.
Do not provide options.
Each question must contain:
- expected_answer: a concise model answer
- answer_rubric: key points that a correct answer should contain
- max_marks: a positive number
"""

    else:
        format_instructions = """
Create long-answer questions suitable for university students.
Do not provide options.
Each question must contain:
- expected_answer: a model answer with the main points
- answer_rubric: marking criteria and important points
- max_marks: a positive number
"""

    prompt = f"""
You are an academic practice-question generator.

Generate exactly {number_of_questions} questions.

Topic: {topic_title}
Question type: {question_type}
Difficulty: {difficulty}

Use ONLY the supplied study material.

Rules:
1. Questions must be answerable from the supplied material.
2. Do not invent facts outside the supplied material.
3. Do not create duplicate questions.
4. Use clear university-level language.
5. Explanations must be supported by the supplied material.
6. Follow the question-format instructions exactly.

Format instructions:
{format_instructions}

Return valid JSON in this structure:

{{
    "questions": [
        {{
            "question_text": "Question text",
            "explanation": "Explanation based on the material",
            "options": [],
            "expected_answer": null,
            "answer_rubric": null,
            "max_marks": 1
        }}
    ]
}}

For MCQ and true_false, fill options, set expected_answer and answer_rubric to null,
and set max_marks to 1.

For short_answer and long_answer, use an empty options array and fill
expected_answer, answer_rubric, and a positive numeric max_marks.

Study material:
{material}
"""

    max_output_tokens = compute_max_output_tokens(question_type, number_of_questions)
    active_client = _get_client()

    best_valid: list[dict] = []
    last_error: str | None = None

    for attempt in range(2):
        try:
            response = active_client.models.generate_content(
                model=settings.gemini_chat_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.2,
                    max_output_tokens=max_output_tokens,
                ),
            )
        except Exception as exc:
            raise GeminiGenerationError(f"Gemini request failed: {exc}") from exc

        valid_questions, error_detail = _extract_valid_questions(
            getattr(response, "text", None),
            question_type,
        )

        if len(valid_questions) >= number_of_questions:
            return valid_questions[:number_of_questions]

        if len(valid_questions) > len(best_valid):
            best_valid = valid_questions

        if error_detail:
            last_error = error_detail
        elif len(valid_questions) != number_of_questions:
            last_error = (
                f"Gemini returned {len(valid_questions)} valid questions, "
                f"expected {number_of_questions}"
            )

        # Retry once if invalid JSON / empty / wrong number of valid questions
        if attempt == 0:
            continue

    if best_valid:
        return best_valid[:number_of_questions]

    raise GeminiGenerationError(
        last_error or "Gemini did not return any valid questions"
    )
