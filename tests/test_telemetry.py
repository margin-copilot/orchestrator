import json

import httpx
from agent_framework import Message
from agent_framework.observability import enable_instrumentation
from margin_copilot_shared.testing.issuer import LocalIssuer
from margin_copilot_shared.testing.telemetry import recorded_spans, texts_in
from opentelemetry.instrumentation.asgi import OpenTelemetryMiddleware
from opentelemetry.trace import SpanKind, StatusCode

from orchestrator.adapters.inbound.http_api import create_http_app
from orchestrator.adapters.outbound.composer import FoundryComposer
from orchestrator.adapters.outbound.condenser import FakeCondenser
from orchestrator.adapters.outbound.fakes import MemoryConversationStore
from orchestrator.adapters.outbound.router import FakeRouter, FoundryRouter
from orchestrator.application.ask import Plan, ask
from orchestrator.application.fast_turn import FastToolFailed, fast_answer
from orchestrator.main import create_app
from tests.fakes import ScriptedChatClient
from tests.test_ask import DATA, POLICY, QUESTION, ScriptedComposer, StubAgent, StubRouter
from tests.test_chat_stream import STREAM, Down, app_for
from tests.test_fast_turn import StubTools
from tests.test_http_api import CLI, ORCHESTRATOR, bearer
from tests.test_templates import MARGIN_Q, RAISE_Q

COMPOSED = "Not allowed: it rose 2.9% on 2026-02-20, in Ramadan (PP-07 §2)."


def says(**fields):
    return Message("assistant", [json.dumps(fields)])


async def test_a_composed_turn_records_each_step():
    agents = {"data-agent": StubAgent(DATA), "policy-agent": StubAgent(POLICY)}
    plan = Plan("agents", ("data-agent", "policy-agent"))
    with recorded_spans() as spans:
        await ask(QUESTION, StubRouter(plan), agents, ScriptedComposer(COMPOSED))
    steps = sorted(spans, key=lambda s: s.start_time)
    assert [s.name for s in steps] == [
        "orchestrator.route",
        "orchestrator.agent",
        "orchestrator.agent",
        "orchestrator.compose",
    ]
    assert steps[0].attributes["margin.plan"] == "data-agent+policy-agent"
    assert {s.attributes["margin.agent"] for s in steps[1:3]} == {"data-agent", "policy-agent"}
    assert steps[3].attributes["margin.attempt"] == 1


async def test_no_question_or_answer_text_reaches_a_span():
    enable_instrumentation(enable_sensitive_data=False)
    router = FoundryRouter(ScriptedChatClient([says(route="data-and-policy")]))
    composer = FoundryComposer(ScriptedChatClient([says(answer=COMPOSED)]))
    agents = {"data-agent": StubAgent(DATA), "policy-agent": StubAgent(POLICY)}
    with recorded_spans() as spans:
        reply = await ask(QUESTION, router, agents, composer)
    assert COMPOSED in reply.answer
    texts = texts_in(spans)
    for content in (QUESTION, DATA.answer, POLICY.answer, COMPOSED, "The user sees the data agent"):
        assert content not in texts
    assert any(s.name.startswith(("chat", "invoke_agent")) for s in spans)


async def test_the_app_is_wrapped_and_untraced_without_a_connection_string(monkeypatch):
    monkeypatch.setenv("ADAPTERS", "fake")
    monkeypatch.delenv("APPLICATIONINSIGHTS_CONNECTION_STRING", raising=False)
    app = create_app()
    assert isinstance(app, OpenTelemetryMiddleware)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://o") as c:
        assert (await c.post("/chat", json={"question": "hi"})).status_code == 401


def _server_status(spans):
    (server,) = [s for s in spans if s.kind == SpanKind.SERVER]
    return server.status.status_code


async def _stream(app, issuer, body):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=OpenTelemetryMiddleware(app)), base_url="http://o"
    ) as c:
        return await c.post("/chat", json=body, headers=bearer(issuer) | STREAM)


async def test_a_streamed_5xx_marks_the_request_failed():
    issuer = LocalIssuer()
    down = app_for(issuer, agents={"data-agent": Down()}, router=FakeRouter("data-agent"))
    with recorded_spans() as spans:
        response = await _stream(down, issuer, {"question": "q"})
    assert response.status_code == 200 and "data-agent unavailable" in response.text
    assert _server_status(spans) == StatusCode.ERROR
    with recorded_spans() as spans:
        await _stream(app_for(issuer), issuer, {"question": "q", "conversation_id": "f" * 32})
    assert _server_status(spans) == StatusCode.UNSET  # a 404 is an answer, not a failure


async def test_a_streamed_turn_puts_no_text_in_spans():
    issuer = LocalIssuer()
    agents = {"data-agent": StubAgent(DATA), "policy-agent": StubAgent(POLICY)}
    router = StubRouter(Plan("agents", ("data-agent", "policy-agent")))
    composed = create_http_app(
        router,
        agents,
        ScriptedComposer(COMPOSED),
        FakeCondenser(),
        MemoryConversationStore(),
        issuer.validator(audience=ORCHESTRATOR, allowed_callers=frozenset({CLI})),
    )
    with recorded_spans() as spans:
        response = await _stream(composed, issuer, {"question": QUESTION})
    assert response.headers["content-type"].startswith("text/event-stream")
    assert COMPOSED in response.text
    texts = texts_in(spans)
    for content in (QUESTION, DATA.answer, POLICY.answer, COMPOSED):
        assert content not in texts


async def test_a_fast_turn_records_its_kind_and_no_text():
    with recorded_spans() as spans:
        reply = await fast_answer(MARGIN_Q, StubTools())
    (fast,) = [s for s in spans if s.name == "orchestrator.fast"]
    assert fast.attributes["margin.fast"] == "margin"
    assert "margin.fallback" not in fast.attributes
    texts = texts_in(spans)
    for content in (MARGIN_Q, reply.answer, "21.3", "Dairy"):
        assert content not in texts


async def test_a_fallback_is_marked_on_its_span():
    failing = StubTools(check_rules=FastToolFailed("proposals-api: answered 403"))
    with recorded_spans() as spans:
        assert await fast_answer(RAISE_Q, failing) is None
    (fast,) = [s for s in spans if s.name == "orchestrator.fast"]
    assert fast.attributes["margin.fast"] == "rules"
    assert fast.attributes["margin.fallback"] == "tool"
    assert RAISE_Q not in texts_in(spans)
