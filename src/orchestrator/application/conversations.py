"""Conversations (D-011, D-041): turns are stored under the owner's oid from the validated token,
so another user's conversation is simply not found. A follow-up is rewritten into a standalone
question from the last turns; agents stay stateless. History never comes from the request."""

import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

from margin_copilot_shared.telemetry import span

from orchestrator.application.ask import (
    Agent,
    ChatReply,
    Composer,
    Progress,
    Router,
    ask,
    quiet,
)
from orchestrator.application.fast_turn import FastTools, fast_answer

HISTORY_TURNS = 10
EXPIRES_AFTER = timedelta(days=7)
CONVERSATION_ID = re.compile(r"[0-9a-f]{32}")


@dataclass(frozen=True)
class Turn:
    question: str
    answer: str
    at: datetime


class ConversationStore(Protocol):
    async def turns(self, owner: str, conversation_id: str) -> list[Turn]: ...

    async def add(self, owner: str, conversation_id: str, turn: Turn) -> None: ...


class Condenser(Protocol):
    async def standalone(self, question: str, history: Sequence[Turn]) -> str: ...


class ConversationNotFound(Exception):
    """Unknown, someone else's, malformed or expired: one answer for all, so it reveals nothing."""


class ConversationsUnavailable(Exception):
    """The conversation store failed; the cause is logged by type only."""


async def chat(
    question: str,
    conversation_id: str | None,
    owner: str,
    now: datetime,
    router: Router,
    agents: Mapping[str, Agent],
    composer: Composer,
    condenser: Condenser,
    store: ConversationStore,
    progress: Progress = quiet,
    fast_tools: FastTools | None = None,
) -> tuple[ChatReply, str]:
    history: list[Turn] = []
    if conversation_id is None:
        conversation_id = uuid.uuid4().hex
    else:
        if not CONVERSATION_ID.fullmatch(conversation_id):
            raise ConversationNotFound
        try:
            history = await store.turns(owner, conversation_id)
        except Exception as error:
            raise ConversationsUnavailable(type(error).__name__) from None
        if not history or now - history[0].at > EXPIRES_AFTER:
            raise ConversationNotFound
    reply = None
    if history:  # a follow-up never takes the fast lane: condensing stays the model's job
        progress("step", {"step": "condense"})
        with span("orchestrator.condense"):
            question_asked = await condenser.standalone(question, history[-HISTORY_TURNS:])
    else:
        question_asked = question
        if fast_tools is not None:
            reply = await fast_answer(question, fast_tools, progress)
    if reply is None:
        reply = await ask(
            question_asked, router, agents, composer, user_question=question, progress=progress
        )
    try:
        await store.add(owner, conversation_id, Turn(question, reply.answer, now))
    except Exception as error:
        raise ConversationsUnavailable(type(error).__name__) from None
    return reply, conversation_id
