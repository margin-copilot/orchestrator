"""The fast lane (D-047): three question shapes answered from code-computed figures and fixed
sentences, before the router. Every failure falls back to the LLM path."""

from typing import Protocol

from margin_copilot_shared.contracts import (
    MarginChangeRequest,
    MarginChangeResult,
    MarginRequest,
    MarginResult,
    RulesCheck,
    RulesVerdict,
)


class FastTools(Protocol):
    async def margin(self, request: MarginRequest) -> MarginResult: ...

    async def margin_change(self, request: MarginChangeRequest) -> MarginChangeResult: ...

    async def check_rules(self, request: RulesCheck) -> RulesVerdict: ...


class FastToolFailed(Exception):
    """Carries only "<service>: <what>": a status or an error type, never a reply's text."""
