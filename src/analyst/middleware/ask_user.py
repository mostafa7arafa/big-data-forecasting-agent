"""Ask user middleware for interactive question-answering during agent execution.

Vendored from ``deepagents-code==0.2.9`` (``deepagents_code/ask_user.py``).
MIT, Copyright (c) LangChain, Inc. — full licence in ``LICENSES/deepagents-code-MIT.txt``.

Local changes from upstream:
- Repointed type imports from ``deepagents_code._ask_user_types`` to
  ``analyst.middleware._ask_user_types``.
- Removed the CLI auto-mode authorization receipt plumbing
  (``AskUserAuthorizationReceipt``, ``ASK_USER_AUTHORIZATION_*``,
  ``_active_turn_id``, ``_context_string``, ``_execution_thread_id``,
  ``thread_id``/``turn_id`` handling in ``_parse_answers``, and the
  ``deepagents_code.auto_mode`` / ``deepagents_code.goal_state_notice`` imports),
  plus the now-unused ``ToolRuntime`` parameter on ``_ask_user``.
- Added ``NON_BUDGET_TOOLS = frozenset({"ask_user", "write_todos"})`` for
  budget exclusion.
- Added the W3 contract adapter functions ``normalize_interrupt`` and
  ``answers_from_resume`` so ``ask_user`` emits the W3 interrupt shape directly
  (``{"questions": [{"id", "text", "type", "options"?, "required"}]}``, with
  ``"Other"`` always last on choice/multi) and accepts W3 resume payloads
  (``{"answers": {id: str | list[str]}}``) alongside upstream's
  ``cancelled``/``error`` statuses.
- Attached structured user-chosen answers in ``ToolMessage.artifact`` on
  answered prompts (omitted on cancelled/error prompts) so ``analyst.turns``
  exempts user-supplied numbers without parsing model-visible text.
- Guarded against parallel ``ask_user`` calls in the same ``AIMessage`` so
  only the first interrupts and any subsequent call receives an error
  ``ToolMessage``.
- Tightened ``ASK_USER_TOOL_DESCRIPTION`` to ask only on genuine ambiguity
  (confidence below 0.75) or listed triggers and never about what the data or
  knowledge already answers.
- Trimmed upstream TUI/auto-mode docstrings and comments, and removed unused
  ``# noqa: E501`` directives flagged by this repository's ruff rules.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, Any, cast, override

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

from langchain.agents.middleware.types import (
    AgentMiddleware,
    ContextT,
    ModelRequest,
    ModelResponse,
    ResponseT,
    ToolCallRequest,
    TracePolicy,
    omit_payload,
)
from langchain.tools import InjectedToolCallId
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.types import Command, interrupt
from pydantic import AfterValidator, Field, ValidationError

from analyst.middleware._ask_user_types import (
    ASK_USER_CANCELLED_ANSWER,
    AskUserRequest,
    Question,
    ValidatedQuestion,
    _validate_questions,
    decode_multi_select_answer,
    encode_multi_select_answer,
    format_ask_user_error_answer,
    format_ask_user_transcript,
)

__all__ = [
    "ASK_USER_SYSTEM_PROMPT",
    "ASK_USER_TOOL_DESCRIPTION",
    "NON_BUDGET_TOOLS",
    "AskUserMiddleware",
    "answers_from_resume",
    "normalize_interrupt",
]

logger = logging.getLogger(__name__)

#: Tools excluded from the soft tool budget (consumed by Task 7's budget middleware).
NON_BUDGET_TOOLS: frozenset[str] = frozenset({"ask_user", "write_todos"})

_TYPE_TO_CONTRACT: dict[str, str] = {
    "multiple_choice": "choice",
    "multi_select": "multi",
    "text": "text",
    "choice": "choice",
    "multi": "multi",
}
_VALID_RESUME_STATUSES = frozenset({"answered", "cancelled", "error"})
_QID_RE = re.compile(r"^q([1-9]\d*)$")


ASK_USER_TOOL_DESCRIPTION = """Ask the user one or more questions when you need clarification or input before proceeding.

Each question can be one of:
- "text": Free-form text response from the user
- "multiple_choice": User selects exactly one of the predefined options (an "Other" option is always available)
- "multi_select": User selects one or more of the predefined options (an "Other" free-form option is always available; filling one reveals an "Add another" slot for more custom values)

For "multiple_choice" and "multi_select" questions, provide a list of choices, each with a non-empty "value". For "multiple_choice" the user picks one option or types a custom answer via the "Other" option; for "multi_select" the user toggles one or more of the provided options and may also add one or more custom free-form Other values among the selected values.

A "multi_select" answer is returned as a JSON array of the selected values, e.g. ["a", "b"] (an optional question the user leaves untouched returns []). "multi_select" choice values and custom Other text may themselves contain commas, quotes, and newlines. A "multiple_choice" value is returned on its own with no escaping, so keep that one to a single line.

By default all questions are required. Set "required" to false for optional questions that the user can skip. Do not include "(required)", "(optional)", "- optional", or similar annotations in the question text — the UI renders that separately based on the "required" field.

Use this tool ONLY when:
- Your reading of the question is genuinely ambiguous (self-rated confidence below 0.75)
- A listed ask trigger applies (unstated measure, time period or grain, segment or filter, forecast vs historical analysis, chart shape — several measures vs one measure split by a category, or several plausible readings)
- You need specific information only the user can provide

Do NOT use this tool for:
- Anything the data or knowledge already answers (check with `describe` and `read_knowledge` first)
- Simple yes/no confirmations (just proceed with your best judgment)
- Questions you can answer yourself from context
- Trivial decisions that don't meaningfully affect the outcome"""

ASK_USER_SYSTEM_PROMPT = """## `ask_user`

You have access to the `ask_user` tool to ask the user questions when you need clarification or input.
Use this tool sparingly - only when you genuinely need information from the user that you cannot determine from context.

When using `ask_user`:
- Be concise and specific with your questions
- Use multiple choice when there are clear options and exactly one applies
- Use multi-select when the user may legitimately pick several of the options
- Use text input when you need free-form responses
- Group related questions into a single ask_user call rather than making multiple calls
- Never ask questions you can answer yourself from the available context"""


def _contract_type(raw_type: object) -> str:
    if isinstance(raw_type, str) and raw_type in _TYPE_TO_CONTRACT:
        return _TYPE_TO_CONTRACT[raw_type]
    msg = f"unsupported ask_user question type: {raw_type!r}"
    raise ValueError(msg)


def _normalize_options(raw_question: Mapping[str, Any]) -> list[str]:
    if "choices" in raw_question:
        raw_items = raw_question.get("choices") or []
    else:
        raw_items = raw_question.get("options") or []
    options = [
        item["value"] if isinstance(item, Mapping) else str(item)
        for item in raw_items
    ]
    cleaned = [opt for opt in options if opt.strip().lower() != "other"]
    cleaned.append("Other")
    return cleaned


def normalize_interrupt(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Adapt an upstream ``AskUserRequest`` into the W3 interrupt contract.

    Produces exactly::

        {
            "questions": [
                {
                    "id": "q1",
                    "text": "...",
                    "type": "choice" | "multi" | "text",
                    "options": [..., "Other"],  # only for choice and multi
                    "required": True | False,
                }
            ]
        }

    Question ids are stable per call (``q1``, ``q2``, ...), and ``"Other"`` is
    always last on ``choice`` and ``multi`` questions (never duplicated).
    """
    raw_questions = raw.get("questions") or []
    questions: list[dict[str, Any]] = []
    for idx, question in enumerate(raw_questions, start=1):
        raw_id = question.get("id")
        qid = raw_id if isinstance(raw_id, str) and raw_id else f"q{idx}"
        text = question["question"] if "question" in question else question["text"]
        qtype = _contract_type(question["type"])
        required = bool(question.get("required", True))
        entry: dict[str, Any] = {
            "id": qid,
            "text": text,
            "type": qtype,
        }
        if qtype in ("choice", "multi"):
            entry["options"] = _normalize_options(question)
        entry["required"] = required
        questions.append(entry)
    return {"questions": questions}


def _sorted_answer_keys(answers: Mapping[Any, Any]) -> list[Any]:
    def key_fn(item: tuple[int, Any]) -> tuple[int, int, int]:
        pos, key = item
        if isinstance(key, str) and (match := _QID_RE.match(key)):
            return (0, int(match.group(1)), pos)
        return (1, pos, pos)

    return [key for _, key in sorted(enumerate(answers.keys()), key=key_fn)]


def answers_from_resume(
    value: object,
    questions: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Adapt a W3 resume payload into the positional shape ``_parse_answers`` expects.

    Accepts ``{"answers": {id: str | list[str]}}`` (with optional ``status``) as
    well as upstream's ``{"status": "cancelled"}`` and
    ``{"status": "error", "error": ...}``. Never raises on malformed input:
    missing required ids, unknown ids, and wrong value types are returned as
    ``{"status": "error", "error": ...}`` so the model receives an explicit
    error ``ToolMessage``.
    """
    if not isinstance(value, Mapping):
        return {
            "status": "error",
            "error": "invalid ask_user response payload",
        }

    if "status" in value:
        raw_status = value["status"]
        if not isinstance(raw_status, str) or raw_status not in _VALID_RESUME_STATUSES:
            return {
                "status": "error",
                "error": "invalid ask_user response status",
            }
        status = raw_status
    else:
        status = "answered"

    if status == "cancelled":
        return {"status": "cancelled"}

    if status == "error":
        raw_error = value.get("error")
        detail = (
            raw_error
            if isinstance(raw_error, str) and raw_error
            else "ask_user interaction failed"
        )
        return {"status": "error", "error": detail}

    if "answers" not in value:
        return {
            "status": "error",
            "error": "missing ask_user answers payload",
        }

    raw_answers = value["answers"]
    if not isinstance(raw_answers, Mapping):
        return {
            "status": "error",
            "error": (
                "invalid ask_user answers payload: expected mapping of question id "
                f"to answer, got {type(raw_answers).__name__}"
            ),
        }

    if questions is not None:
        expected: list[tuple[str, str, bool]] = []
        for idx, question in enumerate(questions, start=1):
            raw_id = question.get("id")
            qid = raw_id if isinstance(raw_id, str) and raw_id else f"q{idx}"
            expected.append(
                (qid, _contract_type(question["type"]), bool(question.get("required", True)))
            )

        expected_ids = {qid for qid, _, _ in expected}
        unknown = sorted(str(k) for k in raw_answers if k not in expected_ids)
        if unknown:
            return {
                "status": "error",
                "error": f"unknown ask_user answer id(s): {', '.join(unknown)}",
            }

        ordered: list[str] = []
        for qid, qtype, required in expected:
            if qid not in raw_answers or raw_answers[qid] is None:
                if required:
                    return {
                        "status": "error",
                        "error": f"missing required answer for {qid!r}",
                    }
                ordered.append(encode_multi_select_answer([]) if qtype == "multi" else "")
                continue

            ans = raw_answers[qid]
            if qtype == "multi":
                if not isinstance(ans, list) or not all(
                    isinstance(item, str) for item in ans
                ):
                    return {
                        "status": "error",
                        "error": (
                            f"invalid answer type for {qid!r}: expected list[str], "
                            f"got {type(ans).__name__}"
                        ),
                    }
                ordered.append(encode_multi_select_answer(ans))
            else:
                if not isinstance(ans, str):
                    return {
                        "status": "error",
                        "error": (
                            f"invalid answer type for {qid!r}: expected str, "
                            f"got {type(ans).__name__}"
                        ),
                    }
                ordered.append(ans)
        return {"status": "answered", "answers": ordered}

    ordered_free: list[str] = []
    for key in _sorted_answer_keys(raw_answers):
        if not isinstance(key, str):
            return {
                "status": "error",
                "error": f"invalid answer key type: expected str, got {type(key).__name__}",
            }
        ans = raw_answers[key]
        if isinstance(ans, str):
            ordered_free.append(ans)
        elif isinstance(ans, list) and all(isinstance(item, str) for item in ans):
            ordered_free.append(encode_multi_select_answer(ans))
        else:
            return {
                "status": "error",
                "error": (
                    f"invalid answer type for {key!r}: expected str or list[str], "
                    f"got {type(ans).__name__}"
                ),
            }
    return {"status": "answered", "answers": ordered_free}


def _parse_answers(
    response: object,
    questions: list[Question],
    tool_call_id: str,
) -> Command[Any]:
    """Parse an adapted interrupt response into a `Command` with a `ToolMessage`.

    Supports explicit status signaling from the adapter:

    - `answered` (default): consume provided `answers`. An answer count that does
      not match `questions` is rejected as `error` rather than padded or
      truncated, since either would misattribute answers to questions.
    - `cancelled`: synthesize `(cancelled)` answers
    - `error`: synthesize `(error: ...)` answers

    Malformed payloads are converted into explicit error answers instead of
    silently defaulting to `(no answer)`.
    """
    status: str = "answered"
    local_error_text: str | None = None
    client_error_text: str | None = None
    answers: list[str]
    if not isinstance(response, dict):
        logger.error(
            "ask_user received malformed resume payload "
            "(expected dict, got %s); returning explicit error answers",
            type(response).__name__,
        )
        answers = []
        status = "error"
        local_error_text = "invalid ask_user response payload"
    else:
        response_dict = cast("dict[str, Any]", response)
        response_status = response_dict.get("status")
        if isinstance(response_status, str):
            status = response_status

        if status == "error":
            response_error = response_dict.get("error")
            if isinstance(response_error, str) and response_error:
                client_error_text = response_error

        if "answers" not in response_dict:
            if status == "answered":
                logger.error(
                    "ask_user received resume payload without 'answers'; "
                    "returning explicit error answers"
                )
                answers = []
                status = "error"
                local_error_text = "missing ask_user answers payload"
            else:
                answers = []
        else:
            raw_answers = response_dict["answers"]
            if isinstance(raw_answers, list):
                if not all(isinstance(answer, str) for answer in raw_answers):
                    logger.warning(
                        "ask_user received non-string answer element(s) (%s); "
                        "coercing with str()",
                        ", ".join(
                            sorted(
                                {
                                    type(answer).__name__
                                    for answer in raw_answers
                                    if not isinstance(answer, str)
                                }
                            )
                        ),
                    )
                answers = [str(answer) for answer in raw_answers]
            else:
                logger.error(
                    "ask_user received non-list 'answers' payload (%s); "
                    "returning explicit error answers",
                    type(raw_answers).__name__,
                )
                answers = []
                status = "error"
                local_error_text = "invalid ask_user answers payload"

        match status:
            case "cancelled":
                answers = [ASK_USER_CANCELLED_ANSWER for _ in questions]
            case "answered":
                if len(answers) != len(questions):
                    logger.error(
                        "ask_user answer count mismatch: expected %d, got %d; "
                        "returning explicit error answers",
                        len(questions),
                        len(answers),
                    )
                    status = "error"
                    local_error_text = (
                        f"ask_user answer count mismatch (expected "
                        f"{len(questions)}, got {len(answers)})"
                    )
            case "error":
                pass
            case _:
                logger.error(
                    "ask_user received unknown status %r; returning explicit "
                    "error answers",
                    status,
                )
                answers = []
                status = "error"
                local_error_text = "invalid ask_user response status"

    if status == "error":
        detail = client_error_text or local_error_text or "ask_user interaction failed"
        answers = [format_ask_user_error_answer(detail) for _ in questions]

    artifact: dict[str, Any] | None = None
    if status == "answered":
        answered_map: dict[str, str | list[str]] = {}
        for idx, (question, answer) in enumerate(
            zip(questions, answers, strict=True), start=1
        ):
            raw_id = question.get("id")
            qid = raw_id if isinstance(raw_id, str) and raw_id else f"q{idx}"
            if question.get("type") == "multi_select":
                decoded = decode_multi_select_answer(answer)
                answered_map[qid] = decoded if decoded is not None else [answer]
            else:
                answered_map[qid] = answer
        artifact = {"status": "answered", "answers": answered_map}

    result_text = format_ask_user_transcript(questions, answers)
    return Command(
        update={
            "messages": [
                ToolMessage(
                    result_text,
                    name="ask_user",
                    tool_call_id=tool_call_id,
                    artifact=artifact,
                    status="error" if status == "error" else "success",
                )
            ],
        }
    )


_PARALLEL_ASK_ERROR = (
    "ERROR: ask one ask_user at a time; combine related questions into a single "
    "ask_user call."
)


def _is_parallel_ask_user(request: ToolCallRequest) -> bool:
    """Return True if an earlier ``ask_user`` call sits in the same AI message."""
    if request.tool_call.get("name") != "ask_user":
        return False
    state = request.state if isinstance(request.state, Mapping) else {}
    call_id = request.tool_call.get("id")
    for message in reversed(state.get("messages") or []):
        if not isinstance(message, AIMessage):
            continue
        calls = message.tool_calls or []
        ids = [c.get("id") for c in calls if c.get("name") == "ask_user"]
        if call_id in ids:
            return ids.index(call_id) > 0
    return False


def _log_rejected_ask_user_call(
    request: ToolCallRequest, result: ToolMessage | Command[Any]
) -> None:
    """Log an `ask_user` call the schema rejected."""
    if (
        request.tool_call["name"] == "ask_user"
        and isinstance(result, ToolMessage)
        and result.status == "error"
    ):
        logger.warning("ask_user rejected the model's arguments: %s", result.content)


class AskUserMiddleware(AgentMiddleware[Any, ContextT, ResponseT]):
    """Middleware that provides an ask_user tool for interactive questioning.

    This middleware adds an `ask_user` tool that allows agents to ask the user
    questions during execution. Questions can be free-form text, multiple choice
    (pick exactly one), or multi-select (pick one or more).
    The tool uses LangGraph interrupts to pause execution and wait for user input,
    emitting the W3 interrupt contract directly and adapting W3 resume payloads.
    """

    trace_policy = TracePolicy(process_inputs=omit_payload)
    """Omit hook inputs from traces by default; set a `TracePolicy` to override."""

    def __init__(
        self,
        *,
        system_prompt: str = ASK_USER_SYSTEM_PROMPT,
        tool_description: str = ASK_USER_TOOL_DESCRIPTION,
    ) -> None:
        """Initialize AskUserMiddleware.

        Args:
            system_prompt: System-level instructions injected into every LLM
                request to guide `ask_user` usage.
            tool_description: Description string passed to the `ask_user` tool
                decorator, visible to the LLM in the tool schema.
        """
        super().__init__()
        self.system_prompt = system_prompt
        self.tool_description = tool_description

        @tool(description=self.tool_description)
        def _ask_user(
            questions: Annotated[
                list[ValidatedQuestion],
                AfterValidator(_validate_questions),
                Field(description="Questions to present to the user."),
            ],
            tool_call_id: Annotated[str, InjectedToolCallId],
        ) -> Command[Any]:
            """Ask the user one or more questions."""
            ask_request = AskUserRequest(
                type="ask_user",
                questions=questions,
                tool_call_id=tool_call_id,
            )
            try:
                response = interrupt(normalize_interrupt(ask_request))
                return _parse_answers(
                    answers_from_resume(response, questions),
                    questions,
                    tool_call_id,
                )
            except ValidationError as exc:
                msg = (
                    "ask_user failed internally after its arguments were "
                    "validated; this is not a model-authored error"
                )
                raise RuntimeError(msg) from exc

        _ask_user.name = "ask_user"
        self.tools = [_ask_user]

    @override
    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Reject parallel `ask_user` calls, log schema rejections, then pass through."""
        if _is_parallel_ask_user(request):
            logger.warning(
                "ask_user rejected parallel call %s", request.tool_call.get("id")
            )
            return ToolMessage(
                _PARALLEL_ASK_ERROR,
                name="ask_user",
                tool_call_id=request.tool_call["id"],
                status="error",
            )
        result = handler(request)
        _log_rejected_ask_user_call(request, result)
        return result

    @override
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Async twin of `wrap_tool_call`."""
        if _is_parallel_ask_user(request):
            logger.warning(
                "ask_user rejected parallel call %s", request.tool_call.get("id")
            )
            return ToolMessage(
                _PARALLEL_ASK_ERROR,
                name="ask_user",
                tool_call_id=request.tool_call["id"],
                status="error",
            )
        result = await handler(request)
        _log_rejected_ask_user_call(request, result)
        return result

    def wrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], ModelResponse[ResponseT]],
    ) -> ModelResponse[ResponseT] | AIMessage:
        """Inject the ask_user system prompt."""
        if request.system_message is not None:
            new_system_content = [
                *request.system_message.content_blocks,
                {"type": "text", "text": f"\n\n{self.system_prompt}"},
            ]
        else:
            new_system_content = [{"type": "text", "text": self.system_prompt}]
        new_system_message = SystemMessage(
            content=cast("list[str | dict[str, str]]", new_system_content)
        )
        return handler(request.override(system_message=new_system_message))

    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[
            [ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]
        ],
    ) -> ModelResponse[ResponseT] | AIMessage:
        """Inject the ask_user system prompt (async)."""
        if request.system_message is not None:
            new_system_content = [
                *request.system_message.content_blocks,
                {"type": "text", "text": f"\n\n{self.system_prompt}"},
            ]
        else:
            new_system_content = [{"type": "text", "text": self.system_prompt}]
        new_system_message = SystemMessage(
            content=cast("list[str | dict[str, str]]", new_system_content)
        )
        return await handler(request.override(system_message=new_system_message))
