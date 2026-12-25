"""Turn scoping by message ``source``: start detection, turn slice, exempt text.

Two anchors govern a thread:
- **Question start** (:func:`question_start_index`, aliased as
  :func:`turn_start_index`): the latest real user question (plain or queued, or
  a ``continue`` that does not follow a partial answer; never a compaction
  summary or worker notification). ``turn_messages`` and ``exempt_text`` anchor
  here so handles fetched before a background wake-up, steer, or post-partial
  Continue stay citable and the original question's numbers stay exempt.
  A woken run is the exception once its task has a recorded question:
  :func:`answered_scopes` pairs the run with that question's messages instead.
- **Run start** (:func:`run_start_index`): a question start,
  a ``continue`` message, or a background worker notification. Trace boundaries
  and interrupted-turn detection anchor here so each woken or continued run is
  recorded as its own run.
"""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from typing import Any, TypeGuard

from deepagents.middleware.rubric import RUBRIC_GRADER_MESSAGE_SOURCE
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
    get_notification_metadata,
)

from analyst.background import is_background_notification, notification_task_id

__all__ = [
    "ANSWER_KEY",
    "COMPACTION_SOURCE",
    "CONTINUE_SOURCE",
    "REFINED_NOTE",
    "RUN_ID_KEY",
    "SOURCE_KEY",
    "STOPPED_NOTE",
    "TURN_START_SOURCES",
    "answered_question_ids",
    "answered_scopes",
    "exempt_text",
    "is_compaction_summary",
    "is_rubric_feedback",
    "is_run_start",
    "is_turn_start",
    "message_text",
    "question_start_index",
    "run_start_index",
    "source_of",
    "turn_messages",
    "turn_start_index",
    "with_continue_notes",
    "with_stopped_notes",
    "without_answer_record",
]

#: ``additional_kwargs`` key carrying the turn's structured ``Answer`` record.
ANSWER_KEY = "analyst_answer"
#: ``additional_kwargs`` key carrying the id of the run that wrote the answer.
RUN_ID_KEY = "analyst_run_id"
#: ``lc_source`` tag on pre-H1 compaction summary messages kept in older threads.
COMPACTION_SOURCE = "compaction"
#: ``source`` tag on Continue messages sent after a partial answer.
CONTINUE_SOURCE = "continue"
#: key on ``additional_kwargs`` / ``response_metadata`` tagging message provenance.
SOURCE_KEY = "source"
#: human message sources that always start a new turn.
TURN_START_SOURCES: frozenset[str | None] = frozenset({None, "queue"})
#: added to a stopped question in what the model is sent.
STOPPED_NOTE = (
    "<system-reminder>This question was stopped before it was answered. It is only "
    "context: do not answer it unless the user asks for it again."
    "</system-reminder>"
)
#: the same when the next message is a steer an earlier run gave back.
REFINED_NOTE = (
    "<system-reminder>This question was not answered. The next message refines it."
    "</system-reminder>"
)
#: added to a Continue: the answer record that holds the list is not sent to the model.
CONTINUE_NOTE = (
    "<system-reminder>Your last answer was partial. Finish the work it left, using the "
    "results you already have, and answer with only what is new: the user still sees "
    "the partial answer. Still to do:\n{items}</system-reminder>"
)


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


def _answer_record(message: Any) -> Mapping[str, Any] | None:
    """The structured ``analyst_answer`` dict riding on an answer AI message, or None."""
    if isinstance(message, Mapping):
        kwargs = message.get("additional_kwargs")
        record = kwargs.get(ANSWER_KEY) if isinstance(kwargs, Mapping) else None
        return record if isinstance(record, Mapping) else None
    if not isinstance(message, AIMessage):
        return None
    kwargs = getattr(message, "additional_kwargs", None)
    record = kwargs.get(ANSWER_KEY) if isinstance(kwargs, Mapping) else None
    return record if isinstance(record, Mapping) else None


def without_answer_record[M: BaseMessage](message: M) -> M:
    """``message`` as a model is sent it: without the bulky answer record."""
    kwargs = message.additional_kwargs
    if not isinstance(message, AIMessage) or not {ANSWER_KEY, RUN_ID_KEY} & kwargs.keys():
        return message
    kept = {k: v for k, v in kwargs.items() if k not in (ANSWER_KEY, RUN_ID_KEY)}
    return message.model_copy(update={"additional_kwargs": kept})


def _is_plain_or_queued_start(message: BaseMessage) -> bool:
    return (
        isinstance(message, HumanMessage)
        and not is_compaction_summary(message)
        and not is_rubric_feedback(message)
        and not is_background_notification(message)
        and source_of(message) in TURN_START_SOURCES
    )


def _previous_partial(
    messages: Sequence[BaseMessage], index: int
) -> Mapping[str, Any] | None:
    """The last answer record before ``index`` in the current turn, when it was partial."""
    for j in range(index - 1, -1, -1):
        msg = messages[j]
        record = _answer_record(msg)
        if record is not None:
            return record if record.get("partial") else None
        if _is_plain_or_queued_start(msg):
            return None
    return None


def is_turn_start(
    message: BaseMessage, *, previous_partial: bool = False
) -> TypeGuard[HumanMessage]:
    """Whether ``message`` starts a user turn.

    Plain and queued human messages always start a turn (excluding compaction
    summaries, legacy rubric feedback and worker notifications). A ``continue``
    message starts a turn unless the previous answer was partial
    (``previous_partial=True``).
    """
    if (
        not isinstance(message, HumanMessage)
        or is_compaction_summary(message)
        or is_rubric_feedback(message)
        or is_background_notification(message)
    ):
        return False
    source = source_of(message)
    if source in TURN_START_SOURCES:
        return True
    return source == CONTINUE_SOURCE and not previous_partial


def is_run_start(message: BaseMessage) -> TypeGuard[HumanMessage]:
    """Whether ``message`` starts a run: a user/queued question, Continue, or worker note."""
    if (
        not isinstance(message, HumanMessage)
        or is_compaction_summary(message)
        or is_rubric_feedback(message)
    ):
        return False
    source = source_of(message)
    return (
        is_background_notification(message)
        or source in TURN_START_SOURCES
        or source == CONTINUE_SOURCE
    )


def _starts_question(messages: Sequence[BaseMessage], index: int) -> bool:
    msg = messages[index]
    prev_partial = (
        _previous_partial(messages, index) is not None
        if isinstance(msg, HumanMessage) and source_of(msg) == CONTINUE_SOURCE
        else False
    )
    return is_turn_start(msg, previous_partial=prev_partial)


def question_start_index(messages: Sequence[BaseMessage]) -> int | None:
    """Index of the latest real user question (not a worker note), or None."""
    for i in range(len(messages) - 1, -1, -1):
        if _starts_question(messages, i):
            return i
    return None


def turn_start_index(messages: Sequence[BaseMessage]) -> int | None:
    """Index of the latest turn-starting user message, or None when none exists."""
    return question_start_index(messages)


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


def _owners(
    messages: Sequence[BaseMessage], woken_runs: Mapping[str, Sequence[str]]
) -> list[Sequence[str]]:
    """For each message, the ids of the questions its run answered."""
    owners: list[Sequence[str]] = []
    current: Sequence[str] = ()
    for i, message in enumerate(messages):
        if _starts_question(messages, i):
            current = (message.id,) if message.id else ()
        elif message.id in woken_runs:
            current = woken_runs[message.id]
        owners.append(current)
    return owners


def _unanswered_notes(messages: Sequence[BaseMessage], start: int) -> list[BaseMessage]:
    """Notifications before ``start`` whose own run failed: no answer came after them."""
    notes: list[BaseMessage] = []
    for message in reversed(messages[:start]):
        if _answer_record(message) is not None:
            break
        if is_background_notification(message):
            notes.insert(0, message)
    return notes


def answered_question_ids(
    messages: Sequence[BaseMessage],
    start: int | None,
    contexts: Mapping[str, Any] | None,
    woken_runs: Mapping[str, Sequence[str]] | None,
) -> list[str] | None:
    """Ids of the questions a background result's run (from ``start``) answers.

    ``contexts`` are the thread's ``background_contexts``. Every notification
    in the run adds its task's question, and so does an earlier one no run
    answered. ``None`` means the run answers the latest question: a user's own
    question, or tasks with no recorded question.
    """
    if start is None or _starts_question(messages, start):
        return None
    latest = question_start_index(messages[:start])
    latest_id = messages[latest].id if latest is not None else None
    ids: list[str | None] = []
    if not is_background_notification(messages[start]):
        # A Continue goes on with the questions of the run before it.
        owners = _owners(messages[:start], woken_runs or {})
        ids.extend(owners[-1] if owners else ())
    for message in [*messages[start:], *_unanswered_notes(messages, start)]:
        if is_background_notification(message):
            context = (contexts or {}).get(notification_task_id(message) or "")
            known = isinstance(context, Mapping)
            ids.append(context.get("question_message_id") if known else None)
    if not any(ids):
        return None
    return list(dict.fromkeys(q for i in ids if (q := i or latest_id)))


def answered_scopes(
    messages: Sequence[BaseMessage],
    start: int | None,
    contexts: Mapping[str, Any] | None,
    woken_runs: Mapping[str, Sequence[str]] | None,
) -> list[list[BaseMessage]]:
    """The thread as each question answered by the run from ``start`` sees it.

    One list per question: that question, the messages of its runs, and the
    current run. A run that answers the latest question sees the whole thread.
    Notifications left by failed runs count as part of the current run. Use
    :func:`turn_messages` and :func:`exempt_text` on each.
    """
    if start is None:
        return [list(messages)]
    run = [messages[start], *_unanswered_notes(messages, start), *messages[start + 1 :]]
    ids = answered_question_ids(messages, start, contexts, woken_runs)
    if ids is None:
        return [[*messages[:start], *run]]
    owners = _owners(messages[:start], woken_runs or {})
    return [
        [
            *(m for m, own in zip(messages, owners, strict=False) if question in own),
            *run,
        ]
        for question in ids
    ]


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


def with_stopped_notes(
    messages: Sequence[BaseMessage], woken_runs: Mapping[str, Sequence[str]] | None
) -> list[BaseMessage]:
    """``messages`` as the model is sent them: an unanswered question says so.

    A user question is unanswered when, with no answer in between, another user
    question follows it, or a background result starts a run that answers other
    questions (``woken_runs``, the current run included). A question keeps its
    first note, so the cached prompt prefix changes at most once per stop.
    """
    out = list(messages)
    pending: int | None = None  # index of the latest question with no answer yet

    def mark(note: str) -> None:
        if pending is not None:
            out[pending] = _with_note(messages[pending], note)

    for i, message in enumerate(messages):
        if _is_plain_or_queued_start(message):
            returned_steer = "note" in message.additional_kwargs
            mark(REFINED_NOTE if returned_steer else STOPPED_NOTE)
            pending = i
        elif pending is not None and message.id in (woken_runs or {}):
            if messages[pending].id not in woken_runs[message.id]:
                mark(STOPPED_NOTE)
                pending = None
        elif isinstance(message, AIMessage) and not message.tool_calls:
            pending = None
    return out


def _continue_was_stopped(
    messages: Sequence[BaseMessage], index: int, woken_runs: Mapping[str, Sequence[str]]
) -> bool:
    """Whether another question's run follows the Continue at ``index`` with no answer between."""
    owners = _owners(messages[:index], woken_runs)
    questions = set(owners[-1]) if owners else set()
    for message in messages[index + 1 :]:
        if isinstance(message, AIMessage) and not message.tool_calls:
            return False
        if _is_plain_or_queued_start(message):
            return True
        if message.id in woken_runs and questions.isdisjoint(woken_runs[message.id]):
            return True
    return False


def with_continue_notes(
    messages: Sequence[BaseMessage], woken_runs: Mapping[str, Sequence[str]] | None = None
) -> list[BaseMessage]:
    """``messages`` as the model is sent them: a Continue names the work left.

    The list comes from the partial answer it follows. A Continue after a
    complete answer is a plain message and gets no note. One stopped before
    another question's run says so instead, like a stopped question.
    """
    out = list(messages)
    for i, message in enumerate(messages):
        if not isinstance(message, HumanMessage) or source_of(message) != CONTINUE_SOURCE:
            continue
        record = _previous_partial(messages, i)
        if record is None:
            continue
        if _continue_was_stopped(messages, i, woken_runs or {}):
            out[i] = _with_note(message, STOPPED_NOTE)
            continue
        left = [x for x in record.get("remaining") or () if isinstance(x, str) and x.strip()]
        items = "".join(f"- {html.escape(' '.join(x.split()), quote=False)}\n" for x in left)
        if items:
            out[i] = _with_note(message, CONTINUE_NOTE.format(items=items))
    return out


def _with_note(message: BaseMessage, note: str) -> BaseMessage:
    content = message.content
    if isinstance(content, str):
        noted: Any = f"{content}\n\n{note}"
    else:
        noted = [*content, {"type": "text", "text": note}]
    return message.model_copy(update={"content": noted})
