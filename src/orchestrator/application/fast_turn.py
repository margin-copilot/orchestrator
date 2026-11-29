"""The fast lane (D-047): a standalone question in one of three shapes is answered from the tools,
run as the user, and fixed sentences, before the router. A tool failure or a reply the sentences
don't cover returns None, and the question takes the LLM path unchanged; bugs still raise."""

import logging
from typing import Protocol

from margin_copilot_shared.contracts import (
    MarginChangeRequest,
    MarginChangeResult,
    MarginRequest,
    MarginResult,
    RulesCheck,
    RulesVerdict,
)
from margin_copilot_shared.telemetry import span

from orchestrator.application.ask import ChatReply, Progress, quiet
from orchestrator.domain.fast_lane import (
    ChangeAsked,
    Intent,
    MarginAsked,
    RaiseAsked,
    month_end,
    parse,
)
from orchestrator.domain.templates import Worded, change_answer, margin_answer, raise_answer

log = logging.getLogger(__name__)


class FastTools(Protocol):
    async def margin(self, request: MarginRequest) -> MarginResult: ...

    async def margin_change(self, request: MarginChangeRequest) -> MarginChangeResult: ...

    async def check_rules(self, request: RulesCheck) -> RulesVerdict: ...

    async def warm(self, user_token: str) -> None: ...


class FastToolFailed(Exception):
    """Carries only "<service>: <what>": a status or an error type, never a reply's text."""


# Each shape's span label and the services the reply names (D-029's `agents`).
KINDS = {
    MarginAsked: ("margin", ("data-agent",)),
    ChangeAsked: ("margin_change", ("data-agent",)),
    RaiseAsked: ("rules", ("proposals-api",)),
}


async def _worded(intent: Intent, tools: FastTools) -> Worded | None:
    match intent:
        case MarginAsked(category=category, region=region, month=month):
            request = MarginRequest(
                start=month, end=month_end(month), region=region, category=category
            )
            return margin_answer(intent, await tools.margin(request))
        case ChangeAsked(category=category, region=region, before=before, after=after):
            periods = MarginChangeRequest(
                before_start=before,
                before_end=month_end(before),
                after_start=after,
                after_end=month_end(after),
                region=region,
                category=category,
            )
            return change_answer(intent, await tools.margin_change(periods))
        case RaiseAsked(product=product, region=region, percent=percent):
            check = RulesCheck(product=product, region=region, change_pct=percent)
            return raise_answer(intent, await tools.check_rules(check))


async def fast_answer(
    question: str, tools: FastTools, progress: Progress = quiet
) -> ChatReply | None:
    intent = parse(question)
    if intent is None:
        return None
    progress("step", {"step": "fast"})
    kind, agents = KINDS[type(intent)]
    with span("orchestrator.fast", **{"margin.fast": kind}) as fast:
        try:
            worded = await _worded(intent, tools)
        except FastToolFailed as failed:
            fast.set_attribute("margin.fallback", "tool")
            log.warning("fast lane fell back: %s", failed)
            return None
        if worded is None:
            fast.set_attribute("margin.fallback", "template")
            return None
    return ChatReply(worded.answer, worded.refusal, agents, worded.citations)
