"""The fast lane's tool calls: a fresh OBO token per call, only a 200 within the size cap that fits
the shared contract counts as a reply; anything else is FastToolFailed (the LLM path answers)."""

import json
from datetime import date
from decimal import Decimal

import httpx
import pytest
from margin_copilot_shared.contracts import (
    MarginChangeRequest,
    MarginRequest,
    MarginResult,
    RulesCheck,
    RulesVerdict,
)
from margin_copilot_shared.security.context import RequestContext, request_scope
from margin_copilot_shared.security.obo import OboFailed
from margin_copilot_shared.testing.issuer import LocalIssuer

from orchestrator.adapters.outbound.fast_tools import MAX_REPLY_BYTES, HttpFastTools
from orchestrator.application.fast_turn import FastToolFailed
from tests.test_templates import FIGURES, STORY, WITHIN

DATA_SCOPE = "api://data-agent/access_as_user"
PROPOSALS_SCOPE = "api://proposals-api/access_as_user"
MARGIN = MarginRequest(
    start=date(2026, 10, 1), end=date(2026, 10, 31), region="N", category="Dairy"
)
CHANGE = MarginChangeRequest(
    before_start=date(2026, 9, 1),
    before_end=date(2026, 9, 30),
    after_start=date(2026, 10, 1),
    after_end=date(2026, 10, 31),
    region="N",
    category="Dairy",
)
CHECK = RulesCheck(product="uht milk 1 l", region="N", change_pct=Decimal("3.6"))


class Exchange:
    def __init__(self, error=None):
        self.calls, self.error = [], error

    def __call__(self, user_token, scopes):
        self.calls.append((user_token, list(scopes)))
        if self.error:
            raise self.error
        return f"obo-{len(self.calls)}"


def tools(handler, exchange=None):
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return HttpFastTools(
        "http://data-agent/",
        DATA_SCOPE,
        "http://proposals-api/",
        PROPOSALS_SCOPE,
        exchange or Exchange(),
        http,
    )


@pytest.fixture
def user():
    issuer = LocalIssuer()
    token = issuer.issue(audience="orchestrator", azp="cli", oid="north-mgr")
    validator = issuer.validator(audience="orchestrator", allowed_callers=frozenset({"cli"}))
    with request_scope(RequestContext(caller=validator.validate(token), token=token)):
        yield token


def replying(body, status=200, seen=None):
    def handler(request):
        if seen is not None:
            seen.append(request)
        content = body if isinstance(body, bytes) else body.model_dump_json().encode()
        return httpx.Response(status, content=content)

    return handler


async def test_each_call_carries_a_fresh_obo_token_for_its_service(user):
    exchange, seen = Exchange(), []
    margin_tools = tools(replying(FIGURES, seen=seen), exchange)
    await margin_tools.margin(MARGIN)
    rules_tools = tools(replying(WITHIN, seen=seen), exchange)
    await rules_tools.check_rules(CHECK)
    assert exchange.calls == [(user, [DATA_SCOPE]), (user, [PROPOSALS_SCOPE])]
    assert [r.headers["Authorization"] for r in seen] == ["Bearer obo-1", "Bearer obo-2"]
    assert [str(r.url) for r in seen] == [
        "http://data-agent/tools/margin",
        "http://proposals-api/rules/check",
    ]
    assert [r.method for r in seen] == ["POST", "POST"]
    assert json.loads(seen[0].content) == MARGIN.model_dump(mode="json")
    assert json.loads(seen[1].content) == CHECK.model_dump(mode="json")


async def test_a_valid_reply_comes_back_as_the_contract(user):
    seen = []
    assert await tools(replying(FIGURES)).margin(MARGIN) == FIGURES
    assert await tools(replying(STORY, seen=seen)).margin_change(CHANGE) == STORY
    assert str(seen[0].url) == "http://data-agent/tools/margin-change"
    assert await tools(replying(WITHIN)).check_rules(CHECK) == WITHIN
    no_access = RulesVerdict(refusal="no_access")
    assert await tools(replying(no_access)).check_rules(CHECK) == no_access
    assert await tools(replying(MarginResult(refusal="no_access"))).margin(MARGIN) == MarginResult(
        refusal="no_access"
    )


async def test_a_reply_that_breaks_the_contract_is_a_failure(user):
    extra = json.dumps(FIGURES.model_dump(mode="json") | {"rows": []}).encode()
    with pytest.raises(FastToolFailed) as failed:
        await tools(replying(extra)).margin(MARGIN)
    assert str(failed.value) == "data-agent: reply broke the contract"
    with pytest.raises(FastToolFailed, match="^data-agent: reply broke the contract$"):
        await tools(replying(b"not json")).margin_change(CHANGE)


async def test_a_reply_over_the_size_cap_is_a_failure(user):
    padded = FIGURES.model_dump_json().encode() + b" " * MAX_REPLY_BYTES
    with pytest.raises(FastToolFailed) as failed:
        await tools(replying(padded)).margin(MARGIN)
    assert str(failed.value) == "data-agent: reply too large"
    assert MAX_REPLY_BYTES == 64_000


async def test_a_non_200_is_a_failure_naming_only_the_service_and_status(user):
    forbidden = b'{"error": "no pricing role in your token"}'
    with pytest.raises(FastToolFailed) as failed:
        await tools(replying(forbidden, status=403)).check_rules(CHECK)
    assert str(failed.value) == "proposals-api: answered 403"


@pytest.mark.parametrize("error", [OboFailed("invalid_grant"), RuntimeError("identity down")])
async def test_a_failed_token_exchange_is_a_failure(user, error):
    calls = []
    with pytest.raises(FastToolFailed) as failed:
        await tools(replying(FIGURES, seen=calls), Exchange(error)).margin(MARGIN)
    assert str(failed.value) == f"data-agent: token exchange failed: {type(error).__name__}"
    assert calls == []


async def test_a_network_error_is_a_failure(user):
    def unreachable(request):
        raise httpx.ConnectError("connection refused")

    with pytest.raises(FastToolFailed) as failed:
        await tools(unreachable).check_rules(CHECK)
    assert str(failed.value) == "proposals-api: call failed: ConnectError"
