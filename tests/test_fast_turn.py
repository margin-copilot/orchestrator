"""The fast turn (D-047): a matching standalone question is answered from the tools and fixed
sentences, before the router; anything else, or any failure, takes the LLM path unchanged."""

from datetime import date
from decimal import Decimal

import pytest
from margin_copilot_shared.contracts import (
    MarginChangeRequest,
    MarginChangeResult,
    MarginRequest,
    RulesCheck,
    RulesVerdict,
)

from orchestrator.adapters.outbound.composer import FakeComposer
from orchestrator.adapters.outbound.fakes import MemoryConversationStore
from orchestrator.adapters.outbound.router import FakeRouter
from orchestrator.application.ask import quiet
from orchestrator.application.conversations import Turn, chat
from orchestrator.application.fast_turn import FastToolFailed
from tests.test_conversations import NOW, Echo, RecordingCondenser
from tests.test_templates import CHANGE_Q, FIGURES, MARGIN_Q, RAISE_Q, STORY, WITHIN, verdict


class StubTools:
    """Returns its fixtures, or raises what it's given; records every request."""

    def __init__(self, margin=FIGURES, margin_change=STORY, check_rules=WITHIN):
        self.replies = {"margin": margin, "margin_change": margin_change, "rules": check_rules}
        self.requests = []

    async def _reply(self, kind, request):
        self.requests.append(request)
        if isinstance(self.replies[kind], Exception):
            raise self.replies[kind]
        return self.replies[kind]

    async def margin(self, request):
        return await self._reply("margin", request)

    async def margin_change(self, request):
        return await self._reply("margin_change", request)

    async def check_rules(self, request):
        return await self._reply("rules", request)


class NoRouter:
    async def route(self, question):
        raise AssertionError("a fast turn never reaches the router")


async def run(question, tools, router=None, conversation_id=None, store=None, events=None):
    agent = Echo()
    reply, cid = await chat(
        question,
        conversation_id,
        "north-mgr",
        NOW,
        router or FakeRouter("data-agent"),
        {"data-agent": agent},
        FakeComposer(),
        RecordingCondenser(),
        store or MemoryConversationStore(),
        progress=quiet if events is None else lambda event, data: events.append((event, data)),
        fast_tools=tools,
    )
    return reply, cid, agent


async def test_a_margin_question_is_answered_by_the_data_tool_without_the_router():
    tools = StubTools()
    reply, _, agent = await run(MARGIN_Q, tools, router=NoRouter())
    assert reply.agents == ("data-agent",) and reply.refusal is None
    assert "21.3%" in reply.answer and agent.asked == []
    assert tools.requests == [
        MarginRequest(start=date(2026, 10, 1), end=date(2026, 10, 31), region="N", category="Dairy")
    ]


async def test_a_why_question_compares_whole_months():
    tools = StubTools()
    reply, _, _ = await run(CHANGE_Q, tools, router=NoRouter())
    assert tools.requests == [
        MarginChangeRequest(
            before_start=date(2026, 9, 1),
            before_end=date(2026, 9, 30),
            after_start=date(2026, 10, 1),
            after_end=date(2026, 10, 31),
            region="N",
            category="Dairy",
        )
    ]
    assert reply.agents == ("data-agent",)
    assert reply.citations == ("PP-03 §2.3", "PP-04 §5", "PP-04 §3.2")


async def test_a_raise_question_asks_proposals_api_and_says_so():
    tools = StubTools()
    reply, _, _ = await run(RAISE_Q, tools, router=NoRouter())
    assert reply.agents == ("proposals-api",) and reply.answer.startswith("Yes.")
    assert tools.requests == [
        RulesCheck(product="uht milk 1 l", region="N", change_pct=Decimal("3.6"))
    ]


async def test_a_raise_outside_the_callers_regions_is_no_access_from_the_tool():
    reply, _, _ = await run(
        RAISE_Q, StubTools(check_rules=RulesVerdict(refusal="no_access")), router=NoRouter()
    )
    assert reply.refusal == "no_access" and reply.agents == ("proposals-api",)
    assert reply.citations == ()


@pytest.mark.parametrize(
    ("question", "failing"),
    [(MARGIN_Q, "margin"), (CHANGE_Q, "margin_change"), (RAISE_Q, "check_rules")],
)
async def test_any_tool_failure_falls_back_to_the_llm_path(question, failing):
    tools = StubTools(**{failing: FastToolFailed("data-agent: answered 502")})
    store = MemoryConversationStore()
    reply, cid, agent = await run(question, tools, store=store)
    assert reply.answer == f"answer to {question}" and reply.agents == ("data-agent",)
    assert agent.asked == [question]
    assert await store.turns("north-mgr", cid) == [Turn(question, reply.answer, NOW)]  # once


async def test_a_why_without_both_months_falls_back_to_the_llm_path():
    tools = StubTools(margin_change=MarginChangeResult(refusal="no_data"))
    reply, _, _ = await run(CHANGE_Q, tools)
    assert reply.answer == f"answer to {CHANGE_Q}"


async def test_a_template_that_declines_falls_back_to_the_llm_path():
    fresh = verdict(
        product="Tomatoes 1 kg",
        tier="A",
        verdict="needs_director",
        approver="director",
        manager_limit_pct=None,
        cap_pct=None,
        clause="PP-04 §3.4",
    )
    reply, _, _ = await run(RAISE_Q, StubTools(check_rules=fresh))
    assert reply.answer == f"answer to {RAISE_Q}" and reply.agents == ("data-agent",)


async def test_an_unexpected_error_is_not_swallowed():
    with pytest.raises(RuntimeError):
        await run(MARGIN_Q, StubTools(margin=RuntimeError("a bug")))


async def test_a_follow_up_never_takes_the_fast_lane():
    store, tools = MemoryConversationStore(), StubTools()
    await store.add("north-mgr", "a" * 32, Turn("q0", "a0", NOW))
    reply, _, _ = await run(MARGIN_Q, tools, conversation_id="a" * 32, store=store)
    assert tools.requests == [] and reply.answer == f"answer to standalone: {MARGIN_Q}"


async def test_a_fast_turn_is_stored_under_the_owner():
    store = MemoryConversationStore()
    reply, cid, _ = await run(MARGIN_Q, StubTools(), store=store)
    assert await store.turns("north-mgr", cid) == [Turn(MARGIN_Q, reply.answer, NOW)]
    assert await store.turns("south-mgr", cid) == []


async def test_a_fast_turn_reports_one_fast_step():
    events = []
    await run(MARGIN_Q, StubTools(), events=events)
    assert events == [("step", {"step": "fast"})]


async def test_a_fallback_reports_fast_then_the_llm_steps():
    events = []
    await run(MARGIN_Q, StubTools(margin=FastToolFailed("data-agent: answered 500")), events=events)
    assert [data["step"] for _, data in events] == ["fast", "route", "data-agent"]


async def test_a_question_the_lane_doesnt_match_reports_no_fast_step():
    events, tools = [], StubTools()
    await run("Who sets the price of olive oil?", tools, events=events)
    assert tools.requests == []
    assert [data["step"] for _, data in events] == ["route", "data-agent"]


async def test_without_tools_the_turn_is_unchanged():
    events = []
    reply, _, agent = await run(MARGIN_Q, None, events=events)
    assert reply.answer == f"answer to {MARGIN_Q}" and agent.asked == [MARGIN_Q]
    assert [data["step"] for _, data in events] == ["route", "data-agent"]
