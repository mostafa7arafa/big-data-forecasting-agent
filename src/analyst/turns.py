"""Turn scoping by message ``source``: start detection, turn slice, exempt text.

Two anchors govern a thread:
- **Question start** (:func:`question_start_index`, aliased as
  :func:`turn_start_index`): the latest real user question (plain or queued;
  never a compaction summary or worker notification). ``turn_messages`` and
  ``exempt_text`` anchor here so handles fetched before a background wake-up
  stay citable and the original question's numbers stay exempt.
- **Run start** (:func:`run_start_index`, :func:`run_starts`): a question start
  or a background worker notification. Trace boundaries and interrupted-turn
  detection anchor here so a woken run is recorded as its own run.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TypeGuard

from deepagents.middleware.rubric import RUBRIC_GRADER_MESSAGE_SOURCE
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    ToolMessage,
    get_notification_metadata,
)

from analyst.background import is_background_notification

__all__ = [
    "COMPACTION_SOURCE",
    "NON_START_SOURCES",
    "SOURCE_KEY",
    "TURN_START_SOURCES",
    "exempt_text",
    "is_compaction_summary",
    "is_rubric_feedback",
    "is_run_start",
    "is_turn_start",
    "message_text",
    "question_start_index",
    "run_start_index",
    "run_starts",
    "source_of",
    "turn_messages",
    "turn_start_index",
]

#: ``lc_source`` tag on pre-H1 compaction summary messages kept in older threads.
COMPACTION_SOURCE = "compaction"
#: key on ``additional_kwargs`` / ``response_metadata`` tagging message provenance.
SOURCE_KEY = "source"
#: human message sources that start a new turn.
TURN_START_SOURCES: frozenset[str | None] = frozenset({None, "queue"})
#: human message sources that belong to the current turn rather than starting one.
NON_START_SOURCES: frozenset[str] = frozenset({"steer", "continue", "verify", "plan"})


def is_compaction_summary(message: object) -> bool:
    """Whether ``message`` is a pre-H1 compaction digest (a locator, not trust)."""
    if isinstance(message, Mapping):
        kwargs = message.get("additional_kwargs")
        return isinstance(kwargs, Mapping) and kwargs.get("lc_source") == COMPACTION_SOURCE
    meta = (
        get_notification_metadata(message)
        if hasattr(message, "additional_kwargs")
        else None
    )
    return meta is not None and meta["source"] == COMPACTION_SOURCE


def source_of(message: Any) -> str | None:
    """The message's ``source`` tag from ``additional_kwargs`` or ``response_metadata``."""
    for location in ("additional_kwargs", "response_metadata"):
        meta = (
            message.get(location)
            if isinstance(message, Mapping)
            else getattr(message, location, None)
        )
        if isinstance(meta, Mapping) and isinstance(meta.get(SOURCE_KEY), str):
            return meta[SOURCE_KEY]
    return None


def message_text(message: BaseMessage) -> str:
    """Plain text of ``message``; joins text parts when content is a list of blocks."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        part if isinstance(part, str) else str(part.get("text", ""))
        for part in content
        if isinstance(part, str | dict)
    )


def is_rubric_feedback(message: object) -> bool:
    """Whether ``message`` is a legacy revision prompt from removed ``RubricMiddleware``.

    Kept for backwards compatibility: older persisted thread checkpoints may still
    contain rubric feedback ``HumanMessage``s, and they must never be treated as
    a turn or run start.
    """
    if isinstance(message, Mapping):
        kwargs = message.get("additional_kwargs")
        return (
            isinstance(kwargs, Mapping)
            and kwargs.get("lc_source") == RUBRIC_GRADER_MESSAGE_SOURCE
        )
    meta = (
        get_notification_metadata(message)
        if hasattr(message, "additional_kwargs")
        else None
    )
    return meta is not None and meta["source"] == RUBRIC_GRADER_MESSAGE_SOURCE


def is_turn_start(message: BaseMessage) -> TypeGuard[HumanMessage]:
    """Whether ``message`` starts a user turn (plain or queued; not a worker note)."""
    return (
        isinstance(message, HumanMessage)
        and not is_compaction_summary(message)
        and not is_rubric_feedback(message)
        and not is_background_notification(message)
        and source_of(message) in TURN_START_SOURCES
    )


def is_run_start(message: BaseMessage) -> TypeGuard[HumanMessage]:
    """Whether ``message`` starts a run: a user/queued question or worker notification."""
    if (
        not isinstance(message, HumanMessage)
        or is_compaction_summary(message)
        or is_rubric_feedback(message)
    ):
        return False
    return is_background_notification(message) or source_of(message) in TURN_START_SOURCES


def question_start_index(messages: Sequence[BaseMessage]) -> int | None:
    """Index of the latest real user question (not a worker note), or None."""
    for i in range(len(messages) - 1, -1, -1):
        if is_turn_start(messages[i]):
            return i
    return None


def turn_start_index(messages: Sequence[BaseMessage]) -> int | None:
    """Index of the latest turn-starting user message, or None when none exists."""
    return question_start_index(messages)


def run_starts(messages: Sequence[BaseMessage]) -> list[int]:
    """Indices of every message in ``messages`` that starts a run."""
    return [i for i, message in enumerate(messages) if is_run_start(message)]


def run_start_index(messages: Sequence[BaseMessage]) -> int | None:
    """Index of the latest run-starting message (question or worker note), or None."""
    for i in range(len(messages) - 1, -1, -1):
        if is_run_start(messages[i]):
            return i
    return None


def turn_messages(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """This turn's messages after the question start, inclusive of steers, continues and worker notes.

    Without a question start, every message counts.
    """
    start = question_start_index(messages)
    if start is None:
        return list(messages)
    return list(messages[start + 1 :])


def _ask_user_answer_values(message: BaseMessage) -> list[str]:
    """User-chosen answer values from an answered ``ask_user`` ToolMessage artifact.

    Reads only the structured ``artifact`` attached on answered prompts (never
    the model-visible ``Q:/A:`` transcript), so model-written question text and
    unchosen options are never exempted, and errored or cancelled asks contribute
    nothing.
    """
    if not isinstance(message, ToolMessage) or message.name != "ask_user":
        return []
    if message.status == "error":
        return []
    artifact = message.artifact
    if not isinstance(artifact, Mapping) or artifact.get("status") != "answered":
        return []
    answers = artifact.get("answers")
    if not isinstance(answers, Mapping):
        return []
    values: list[str] = []
    for value in answers.values():
        if isinstance(value, str) and value:
            values.append(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, str) and item:
                    values.append(item)
    return values


def exempt_text(messages: Sequence[BaseMessage]) -> str:
    """Text whose rank/count numbers are exempt from tracing in this turn.

    The question-starting user message's text (never a worker notification)
    plus every ``steer`` message and every answered ``ask_user`` user value
    after it, newline-joined.
    """
    start = question_start_index(messages)
    parts: list[str] = []
    if start is not None:
        text = message_text(messages[start])
        if text:
            parts.append(text)
        tail: Sequence[BaseMessage] = messages[start + 1 :]
    else:
        run_start = run_start_index(messages)
        tail = messages[run_start + 1 :] if run_start is not None else ()
    for message in tail:
        if (
            isinstance(message, HumanMessage)
            and not is_background_notification(message)
            and source_of(message) == "steer"
        ):
            text = message_text(message)
            if text:
                parts.append(text)
        else:
            parts.extend(_ask_user_answer_values(message))
    return "\n".join(parts)
