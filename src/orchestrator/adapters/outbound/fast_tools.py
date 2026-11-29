"""The fast lane's tools over HTTP: data-agent's margin tools and proposals-api's rules check, each
called with a fresh OBO token for that service. Replies are untrusted: only a 200 of at most
MAX_REPLY_BYTES that fits the shared contract counts. Each call, token exchange included, has a
deadline, so a slow tool leaves the LLM path its share of the turn."""

import asyncio
import logging
from decimal import Decimal

import httpx
from margin_copilot_shared.contracts import (
    MarginChangeRequest,
    MarginChangeResult,
    MarginRequest,
    MarginResult,
    RulesCheck,
    RulesVerdict,
)
from margin_copilot_shared.security.context import current_request
from pydantic import BaseModel, ValidationError

from orchestrator.adapters.outbound.a2a_agent import WARM_LIMIT, Exchange
from orchestrator.application.fast_turn import FastToolFailed

MAX_REPLY_BYTES = 64_000
DEADLINE_SECONDS = 10
# The warm-up's call: read-only, it creates nothing; the orchestrator is on no other route's
# allow-list (a 403 at every sign-in would feed the security-signals alert).
WARM_CHECK = RulesCheck(product="warm-up", region="N", change_pct=Decimal(1))
log = logging.getLogger(__name__)


class HttpFastTools:
    def __init__(
        self,
        data_url: str,
        data_scope: str,
        proposals_url: str,
        proposals_scope: str,
        exchange: Exchange,
        http: httpx.AsyncClient,
        timeout: float = DEADLINE_SECONDS,
    ) -> None:
        self._data = ("data-agent", data_url.rstrip("/"), data_scope)
        self._proposals = ("proposals-api", proposals_url.rstrip("/"), proposals_scope)
        self._exchange = exchange
        self._http = http
        self._timeout = timeout

    async def margin(self, request: MarginRequest) -> MarginResult:
        return await self._call(self._data, "tools/margin", request, MarginResult)

    async def margin_change(self, request: MarginChangeRequest) -> MarginChangeResult:
        return await self._call(self._data, "tools/margin-change", request, MarginChangeResult)

    async def check_rules(self, request: RulesCheck) -> RulesVerdict:
        return await self._call(self._proposals, "rules/check", request, RulesVerdict)

    async def warm(self, user_token: str) -> None:
        """Starts proposals-api with a check as the user (D-044's warm-up), so a first fast raise
        question meets a running container. The reply is never read. Best effort: never raises."""
        name, base, scope = self._proposals
        try:
            async with asyncio.timeout(WARM_LIMIT):
                token = await asyncio.to_thread(self._exchange, user_token, [scope])
                headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
                async with self._http.stream(
                    "POST",
                    f"{base}/rules/check",
                    content=WARM_CHECK.model_dump_json(),
                    headers=headers,
                ):
                    pass
        except Exception as error:
            log.warning("warm failed: %s: %s", name, type(error).__name__)

    async def _call[T: BaseModel](
        self, service: tuple[str, str, str], path: str, request: BaseModel, reply: type[T]
    ) -> T:
        name, base, scope = service
        try:
            # Caught here: a TimeoutError reaching the turn would be its 502, not a fallback.
            async with asyncio.timeout(self._timeout):
                body = await self._fetch(name, f"{base}/{path}", scope, request)
        except TimeoutError:
            raise FastToolFailed(f"{name}: timed out") from None
        try:
            return reply.model_validate_json(body)
        except ValidationError:
            raise FastToolFailed(f"{name}: reply broke the contract") from None

    async def _fetch(self, name: str, url: str, scope: str, request: BaseModel) -> bytearray:
        try:
            token = await asyncio.to_thread(self._exchange, current_request().token, [scope])
        except Exception as failed:  # OboFailed, or managed identity or network inside it
            detail = f"token exchange failed: {type(failed).__name__}"
            raise FastToolFailed(f"{name}: {detail}") from None
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        try:
            async with self._http.stream(
                "POST", url, content=request.model_dump_json(), headers=headers
            ) as response:
                if response.status_code != 200:
                    raise FastToolFailed(f"{name}: answered {response.status_code}")
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    body += chunk
                    if len(body) > MAX_REPLY_BYTES:
                        raise FastToolFailed(f"{name}: reply too large")
                return body
        except httpx.HTTPError as failed:
            raise FastToolFailed(f"{name}: call failed: {type(failed).__name__}") from None
