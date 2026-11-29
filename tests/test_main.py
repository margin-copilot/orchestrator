from types import SimpleNamespace

import httpx
import pytest

from orchestrator.main import create_app


async def test_fake_mode_requires_tokens(monkeypatch):
    monkeypatch.setenv("ADAPTERS", "fake")
    app = create_app()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://o") as c:
        assert (await c.post("/chat", json={"question": "hi"})).status_code == 401


AZURE = {
    "ADAPTERS": "azure",
    "TENANT_ID": "11111111-1111-1111-1111-111111111111",
    "CLIENT_ID": "orchestrator-client-id",
    "AZURE_CLIENT_ID": "managed-identity-client-id",
    "ALLOWED_CALLERS": "cli-client-id",
    "DATA_AGENT_URL": "http://data-agent/",
    "DATA_AGENT_SCOPE": "api://data-agent-client-id/access_as_user",
    "POLICY_AGENT_URL": "http://policy-agent/",
    "POLICY_AGENT_SCOPE": "api://policy-agent-client-id/access_as_user",
    "ACTION_AGENT_URL": "http://action-agent/",
    "ACTION_AGENT_SCOPE": "api://action-agent-client-id/access_as_user",
    "FOUNDRY_PROJECT_ENDPOINT": "https://example.services.ai.azure.com/api/projects/example",
    "FOUNDRY_MODEL": "gpt-5-mini",
    "TABLE_ENDPOINT": "https://stexample.table.core.windows.net/",
    "CONVERSATIONS_TABLE": "conversations",
    "ALLOWED_ORIGINS": "https://web.example,http://localhost:5173",
}


@pytest.fixture
def azure_env(monkeypatch):
    for name, value in AZURE.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("orchestrator.main.OboClient", lambda *args: SimpleNamespace(exchange=None))


def test_azure_mode_composes(azure_env):
    assert create_app() is not None


@pytest.mark.parametrize("missing", sorted(set(AZURE) - {"ADAPTERS"}))
def test_azure_mode_has_no_defaults(azure_env, monkeypatch, missing):
    monkeypatch.delenv(missing)
    with pytest.raises(KeyError):
        create_app()


@pytest.mark.parametrize("value", ["-1", "soon"])
def test_a_bad_stream_grace_is_refused(monkeypatch, value):
    monkeypatch.setenv("ADAPTERS", "fake")
    monkeypatch.setenv("STREAM_SHUTDOWN_GRACE_SECONDS", value)
    with pytest.raises(ValueError, match="STREAM_SHUTDOWN_GRACE_SECONDS"):
        create_app()


def test_a_blank_stream_grace_means_the_default(monkeypatch):
    monkeypatch.setenv("ADAPTERS", "fake")
    monkeypatch.setenv("STREAM_SHUTDOWN_GRACE_SECONDS", "")
    assert create_app() is not None


def test_adapters_must_be_set_explicitly(monkeypatch):
    monkeypatch.delenv("ADAPTERS", raising=False)
    with pytest.raises(KeyError):
        create_app()
    monkeypatch.setenv("ADAPTERS", "prod")
    with pytest.raises(ValueError, match="azure or fake"):
        create_app()


@pytest.mark.parametrize("value", ["yes", "ON", "1"])
def test_a_bad_fast_lane_setting_is_refused(monkeypatch, value):
    monkeypatch.setenv("ADAPTERS", "fake")
    monkeypatch.setenv("FAST_LANE", value)
    with pytest.raises(ValueError, match="FAST_LANE"):
        create_app()


FAST = {
    "FAST_LANE": "on",
    "PROPOSALS_API_URL": "http://proposals-api/",
    "PROPOSALS_API_SCOPE": "api://proposals-api-client-id/access_as_user",
}


@pytest.mark.parametrize("missing", ["PROPOSALS_API_URL", "PROPOSALS_API_SCOPE"])
def test_the_fast_lane_needs_the_proposals_api_settings(azure_env, monkeypatch, missing):
    for name, value in FAST.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(missing)
    with pytest.raises(KeyError):
        create_app()


def recording(monkeypatch):
    made = []
    monkeypatch.setattr(
        "orchestrator.main.HttpFastTools", lambda *args, **kw: made.append((*args, kw))
    )
    return made


def test_azure_mode_composes_with_the_fast_lane(azure_env, monkeypatch):
    for name, value in FAST.items():
        monkeypatch.setenv(name, value)
    made = recording(monkeypatch)
    assert create_app() is not None
    ((data_url, data_scope, proposals_url, proposals_scope, exchange, http, kw),) = made
    assert kw == {"timeout": 10}
    assert (data_url, data_scope) == (AZURE["DATA_AGENT_URL"], AZURE["DATA_AGENT_SCOPE"])
    assert (proposals_url, proposals_scope) == (
        FAST["PROPOSALS_API_URL"],
        FAST["PROPOSALS_API_SCOPE"],
    )


@pytest.mark.parametrize("value", [None, "", "off"])
def test_the_fast_lane_is_off_unless_set_on(azure_env, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("FAST_LANE", raising=False)
    else:
        monkeypatch.setenv("FAST_LANE", value)
    made = recording(monkeypatch)
    assert create_app() is not None and made == []


def test_fake_mode_never_wires_the_fast_lane(monkeypatch):
    monkeypatch.setenv("ADAPTERS", "fake")
    monkeypatch.setenv("FAST_LANE", "on")
    made = recording(monkeypatch)
    assert create_app() is not None and made == []


def test_the_fast_tool_deadline_is_a_setting(azure_env, monkeypatch):
    for name, value in FAST.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("FAST_TOOL_TIMEOUT_SECONDS", "2.5")
    made = recording(monkeypatch)
    create_app()
    assert made[0][-1] == {"timeout": 2.5}


@pytest.mark.parametrize("value", ["-1", "soon", "nan", "0", "0.0"])
def test_a_bad_fast_tool_deadline_is_refused(monkeypatch, value):
    monkeypatch.setenv("ADAPTERS", "fake")
    monkeypatch.setenv("FAST_TOOL_TIMEOUT_SECONDS", value)
    with pytest.raises(ValueError, match="FAST_TOOL_TIMEOUT_SECONDS"):
        create_app()


def test_a_zero_stream_grace_is_still_allowed(monkeypatch):
    monkeypatch.setenv("ADAPTERS", "fake")
    monkeypatch.setenv("STREAM_SHUTDOWN_GRACE_SECONDS", "0")
    assert create_app() is not None
