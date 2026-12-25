"""Lightweight types and shared rendering for the ask-user interrupt protocol.

Vendored from ``deepagents-code==0.2.9`` (``deepagents_code/_ask_user_types.py``).
MIT, Copyright (c) LangChain, Inc. — full licence in ``LICENSES/deepagents-code-MIT.txt``.

Local changes from upstream:
- Parenthesised the Python 3.14 (PEP 758) ``except json.JSONDecodeError, RecursionError:``
  clause to ``except (json.JSONDecodeError, RecursionError):`` for Python 3.12 compatibility.
- Removed the CLI auto-mode authorization receipt types and constants
  (``AskUserAuthorizationReceipt``, ``ASK_USER_AUTHORIZATION_METADATA_KEY``,
  ``MAX_ASK_USER_AUTHORIZATION_*``).
- Removed the CLI TUI widget and hook summary types and constants
  (``AskUserAnswered``, ``AskUserCancelled``, ``AskUserWidgetResult``,
  ``AskUserRowSummary``, ``ASK_USER_ANSWERED_SUMMARY``,
  ``ASK_USER_ANSWERED_NO_RESULT_SUMMARY``,
  ``ASK_USER_ANSWERED_NOT_DELIVERED_SUMMARY``, ``ASK_USER_CANCELLED_SUMMARY``,
  ``ASK_USER_FAILED_SUMMARY``).
- Trimmed upstream TUI- and auto-mode-specific docstrings and comments.
"""

from __future__ import annotations

import json
from typing import Annotated, Literal, NotRequired, assert_never, get_args

from pydantic import AfterValidator, Field
from typing_extensions import TypedDict

QuestionType = Literal["text", "multiple_choice", "multi_select"]
"""Supported `ask_user` question types."""

QUESTION_TYPES: frozenset[str] = frozenset(get_args(QuestionType))
"""Runtime membership view of `QuestionType`."""


def _requires_choices(question_type: QuestionType) -> bool:
    """Return whether `question_type` needs a non-empty `choices` list.

    Args:
        question_type: A member of `QuestionType`.

    Returns:
        True if questions of this type must define `choices`.
    """
    if question_type == "text":
        return False
    if question_type in {"multiple_choice", "multi_select"}:
        return True
    assert_never(question_type)


CHOICE_QUESTION_TYPES: frozenset[str] = frozenset(
    question_type
    for question_type in get_args(QuestionType)
    if _requires_choices(question_type)
)
"""Question types that require a non-empty `choices` list."""


def encode_multi_select_answer(values: list[str]) -> str:
    """Encode the selected values of a `multi_select` answer for the wire.

    The answer stays one string so `answers: list[str]` keeps one slot per
    question, positionally matched. JSON is self-delimiting, so values carrying
    commas, quotes, or newlines round-trip exactly.

    Args:
        values: Selected values — toggled predefined choices in choice-list
            order, then custom Other values in slot order.

    Returns:
        The values as a JSON array, e.g. `["a", "b"]`. An empty selection
        encodes as `[]`.
    """
    return json.dumps(values, ensure_ascii=False)


def decode_multi_select_answer(raw: str) -> list[str] | None:
    """Decode a `multi_select` answer produced by `encode_multi_select_answer`.

    Args:
        raw: The raw answer string for a `multi_select` question.

    Returns:
        The selected values, or `None` when `raw` is not a JSON array of
        strings.
    """
    try:
        decoded = json.loads(raw)
    except (json.JSONDecodeError, RecursionError):
        return None
    if not isinstance(decoded, list) or not all(
        isinstance(value, str) for value in decoded
    ):
        return None
    return decoded


def ask_user_answer_is_empty(answer: str, question_type: object) -> bool:
    """Return whether an `ask_user` answer counts as "no answer".

    A bare `.strip()` is wrong for `multi_select`, whose empty encoding is the
    truthy string `[]`. Every other type is empty when it is blank.

    Args:
        answer: The raw answer string for the question.
        question_type: The paired question's `type`.

    Returns:
        `True` when the question has no substantive answer.
    """
    if question_type == "multi_select":
        return not decode_multi_select_answer(answer)
    return not answer.strip()


def _validate_question_text(text: str) -> str:
    """Reject a `question` that is empty or all whitespace.

    Args:
        text: The parsed `question` text to check.

    Returns:
        The same `text`, unchanged.

    Raises:
        ValueError: If `text` has no non-whitespace character.
    """
    if not text.strip():
        msg = "question text must not be blank"
        raise ValueError(msg)
    return text


def _validate_choice(choice: Choice) -> Choice:
    """Reject a choice whose `value` is blank.

    Args:
        choice: The parsed `Choice` to check.

    Returns:
        The same `choice`, unchanged.

    Raises:
        ValueError: If `value` is blank or whitespace-only.
    """
    if not choice["value"].strip():
        msg = f"choice has a blank 'value': {choice!r}"
        raise ValueError(msg)
    return choice


class Choice(TypedDict):
    """A single choice option for a multiple choice or multi-select question."""

    value: Annotated[
        str,
        Field(
            description=(
                "The display label for this choice. Also the text returned as "
                "the answer when this choice is selected. A 'multi_select' answer "
                "is a JSON array, so a value may contain commas, quotes, and "
                "newlines; JSON escaping keeps it exact. A 'multiple_choice' "
                "value is returned on its own with no escaping, so keep that "
                "one to a single line."
            )
        ),
    ]


def _validate_question(question: Question) -> Question:
    """Apply the cross-field rules of a single question.

    Args:
        question: The parsed `Question` to check.

    Returns:
        The same `question`, unchanged.

    Raises:
        ValueError: If the question violates one of the choice-list rules.
    """
    question_type = question["type"]
    question_text = question["question"]
    choices = question.get("choices")
    if question_type in CHOICE_QUESTION_TYPES:
        if not choices:
            msg = (
                f"{question_type} question {question_text!r} requires a "
                f"non-empty 'choices' list"
            )
            raise ValueError(msg)
    elif choices:
        msg = f"{question_type} question {question_text!r} must not define 'choices'"
        raise ValueError(msg)
    return question


class Question(TypedDict):
    """A question to ask the user."""

    question: Annotated[
        str,
        AfterValidator(_validate_question_text),
        Field(description="The question text to display.", min_length=1),
    ]

    type: Annotated[
        QuestionType,
        Field(
            description=(
                "Question type. 'text' for free-form input, 'multiple_choice' for "
                "picking exactly one predefined option, 'multi_select' for picking "
                "one or more predefined options. Both choice types always append an "
                "'Other' free-form option automatically; multi-select can accept "
                "multiple custom Other values (filling one reveals another). A "
                "'multi_select' answer comes back as a JSON array of the selected "
                'values (including any custom Other text), e.g. ["a", "b"]; if '
                "nothing is selected on an optional question the answer is []."
            )
        ),
    ]

    choices: NotRequired[
        Annotated[
            list[Annotated[Choice, AfterValidator(_validate_choice)]],
            Field(
                description=(
                    "Options for 'multiple_choice' and 'multi_select' questions. "
                    "Every choice needs a non-empty 'value'. An 'Other' free-form "
                    "option is always appended automatically for both types; "
                    "multi-select may collect multiple custom Other values. A "
                    "'multi_select' answer is a JSON array of the selected "
                    "values, so values (including custom Other text) may "
                    "contain commas, quotes, and newlines."
                )
            ),
        ]
    ]

    required: NotRequired[
        Annotated[
            bool,
            Field(
                description=(
                    "Whether the user must answer. Defaults to true if omitted."
                ),
                strict=True,
            ),
        ]
    ]


ValidatedQuestion = Annotated[Question, AfterValidator(_validate_question)]
"""A `Question` with its cross-field rules applied during pydantic parsing."""


def _validate_questions(questions: list[ValidatedQuestion]) -> list[ValidatedQuestion]:
    """Reject an empty `questions` list.

    Args:
        questions: The parsed `questions` argument to check.

    Returns:
        The same `questions`, unchanged.

    Raises:
        ValueError: If the list is empty.
    """
    if not questions:
        msg = "ask_user requires at least one question"
        raise ValueError(msg)
    return questions


class AskUserRequest(TypedDict):
    """Request payload sent via interrupt when asking the user questions."""

    type: Literal["ask_user"]
    """Discriminator tag, always `'ask_user'`."""

    questions: Annotated[list[ValidatedQuestion], AfterValidator(_validate_questions)]
    """Questions to present to the user."""

    tool_call_id: str
    """ID of the originating tool call, used to route the response back."""


ASK_USER_NOTHING_SELECTED = "(nothing selected)"
"""Display-only placeholder for a `multi_select` the user left unselected."""

ASK_USER_NO_ANSWER = "(no answer)"
"""Placeholder for a question with no positionally matching answer."""

ASK_USER_CANCELLED_ANSWER = "(cancelled)"
"""Placeholder recorded for every question when the user cancels the prompt."""

ASK_USER_ERROR_ANSWER_PREFIX = "(error: "
"""Prefix of the placeholder recorded for every question when the prompt fails."""


def format_ask_user_error_answer(detail: str) -> str:
    """Render the placeholder answer recorded for every question on failure.

    Args:
        detail: Human-readable reason the prompt failed.

    Returns:
        The `(error: <detail>)` placeholder.
    """
    return f"{ASK_USER_ERROR_ANSWER_PREFIX}{detail})"


def format_ask_user_transcript(questions: list[Question], answers: list[str]) -> str:
    r"""Render questions and answers as the `Q:`/`A:` transcript.

    Args:
        questions: Questions that were asked.
        answers: Answers, positionally matched to `questions`. A missing entry
            falls back to `ASK_USER_NO_ANSWER`; extra entries are dropped.

    Returns:
        Blank-line separated `Q: ...\nA: ...` blocks, one per question.
    """
    blocks = [
        f"Q: {question.get('question', '')}\n"
        f"A: {answers[i] if i < len(answers) else ASK_USER_NO_ANSWER}"
        for i, question in enumerate(questions)
    ]
    return "\n\n".join(blocks)


def render_ask_user_transcript_for_display(
    questions: list[Question], transcript: str
) -> str | None:
    r"""Re-render a transcript with `multi_select` answers unpacked for a human.

    Args:
        questions: The questions that produced `transcript`, in order.
        transcript: Output of `format_ask_user_transcript` for those questions.

    Returns:
        The re-rendered transcript, or `None` when `transcript` does not parse
        as exactly these questions or when no answer needed unpacking.
    """
    if not questions:
        return None
    anchors = [f"Q: {question.get('question', '')}\nA: " for question in questions]
    answers: list[str] = []
    position = 0
    for index, anchor in enumerate(anchors):
        if not transcript.startswith(anchor, position):
            return None
        position += len(anchor)
        if index + 1 == len(anchors):
            answers.append(transcript[position:])
            break
        separator = f"\n\n{anchors[index + 1]}"
        end = transcript.find(separator, position)
        if end == -1 or transcript.find(separator, end + 2) != -1:
            return None
        answers.append(transcript[position:end])
        position = end + 2

    changed = False
    blocks: list[str] = []
    for question, answer in zip(questions, answers, strict=True):
        rendered = answer
        if question.get("type") == "multi_select":
            values = decode_multi_select_answer(answer)
            if values is not None:
                rendered = "\n".join(values) if values else ASK_USER_NOTHING_SELECTED
                changed = changed or rendered != answer
        blocks.append(f"Q: {question.get('question', '')}\nA: {rendered}")
    if not changed:
        return None
    return "\n\n".join(blocks)
