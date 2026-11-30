# Margin Copilot: orchestrator

Margin Copilot orchestrator agent: chat API that calls the specialist agents over A2A.

Part of **Margin Copilot**, a secure multi-agent pricing assistant on Azure, built as a personal learning project.

**Start here:** [margin-copilot/docs](https://github.com/margin-copilot/docs) explains how the whole system works and how the repos fit together.

## Contract

- `POST /chat` with `{"question": "...", "conversation_id": "..."}` (`conversation_id` optional; at most 2,000 characters; any other field is 400) returns `{"answer": "...", "refusal": null, "agents": ["data-agent", "policy-agent"], "citations": ["PP-07 §2"], "conversation_id": "..."}` (D-029). `refusal` is `out_of_scope`, `no_access` or `no_data` when nothing could be answered; `citations` are policy clauses. An unknown, someone else's or expired conversation is 404 `{"error": "conversation not found"}`.
- The same `POST /chat` with `Accept: text/event-stream` streams the turn as server-sent events (D-045), each `data:` one JSON object: `step` (`{"step": "fast" | "condense" | "route" | "data-agent" | "policy-agent" | "action-agent" | "compose"}`, as each stage starts), `lead` (`{"answer": "..."}`, the data agent's reply the moment it arrives in a turn with two agents; the final answer leads with it, or replaces it), then `done` with exactly the JSON body above, or `error` with `{"error": "...", "status": 502}`, the message and status the JSON reply would have had. Bad bodies and tokens are still answered before any stream, as JSON 400/401/403/413. A turn finishes and is stored even if the client leaves; a failure at 500 or above marks the request failed in traces. When the app shuts down (a deploy), an open stream gets `STREAM_SHUTDOWN_GRACE_SECONDS` (default 25 s; infra sets 235 s, within the 240 s Container Apps termination grace) to finish its turn.
- `POST /warm` (D-044) returns `202 {}` at once, then wakes the agents in the background: it fetches each agent's card, which starts its container, and calls the data agent's `/warm` with an OBO token, which resumes a paused database as the user. With the fast lane on it also sends proposals-api a `POST /rules/check` (read-only; the orchestrator's only route there) with an OBO token, so a first "Can I raise" meets a running container; the reply is never read. One warm-up runs at a time per replica; failures are logged as `warm failed: <agent>: <type>`. The web app calls it after sign-in.
- Both routes need a bearer token addressed to this service, with scope `access_as_user`, from an app on `ALLOWED_CALLERS`.
- Errors:
  - 400 for a malformed body, 413 when too large.
  - 401 or 403 for an untrusted token or a disallowed caller.
  - 404 `{"error": "conversation not found"}` for an unknown, someone else's, malformed or expired conversation.
  - 502 `{"error": "conversations unavailable"}` when the conversation store fails.
  - 502 `{"error": "<name> unavailable"}` (`data-agent`, `policy-agent`, `action-agent`, `router`, `condenser` or `orchestrator` for a turn over its limit), also when an agent's reply breaks the shared `AgentReply` contract. The details go only to the log.
- A router (one gpt-5-mini call, structured output) picks one of six routes per question (D-040): the data agent, the policy agent, both, the action agent alone (it only drafts pending proposals), a fixed pointer to the approval screen for requests to approve, reject or list proposals, or a fixed decline for out-of-scope questions. One agent's reply passes through unchanged. Two replies are combined by a composer call (the replies are data: when the policy reply says a supplier note and a policy clause disagree, the policy clause decides, and orders or claimed approvals in a reply are reported, never passed on as advice); code checks that every number in the result appears in a reply or in what the user typed (percentages against percentages, clause IDs as IDs), retries once, and otherwise returns the replies side by side, as it does when the composer fails. If the composer repeats the data agent's reply, only its own text after it is kept (its structured answer allows three times the 4,000-character reply cap, so an echo can't cut its part short); a kept part over 4,000 characters falls back to the replies side by side.
- The fast lane (D-047, with `FAST_LANE=on`): before the router, a standalone question (no `conversation_id`) that matches one of three shapes in full is answered without a model call:
  - (a) a category's margin in a region for a month ("What was dairy margin in the North in October 2026?"), from data-agent's `POST /tools/margin`;
  - (b) why a category's margin changed in a region, in a month (against the month before) or between two months, from data-agent's `POST /tools/margin-change`: the 3 products that moved most, the 3 largest supplier cost changes and the 3 deepest promotions (then a sentence, without figures, when there were more), the price changes, and what the policies say about every cost increase and every unfunded deep promotion;
  - (c) "Can I raise <product> by <x>% in <region>?", from proposals-api's `POST /rules/check`.

  Each call carries a fresh OBO token for that service, and the reply must be a 200 of at most 64,000 bytes that fits the `shared` contract. Fixed sentences word it: numbers only from the reply or the question, policy text only from `CLAUSES`, an abridged copy of PP-03 §2.3 and PP-04 §2.2, §2.3, §3.1–3.4 and §5. `agents` is `["data-agent"]` for (a) and (b) and `["proposals-api"]` for (c); a region outside the caller's access is `no_access`, decided by proposals-api from the token and by the data agent from row-level security (the regions the database lets the caller see). A stream sends `step` `fast`, then `done`. Anything else takes the LLM path below unchanged: a follow-up, a question that matches only in part, a tool failure (any non-200, an oversized reply, a contract break, a failed token exchange, a network error, or a call, token exchange included, over its `FAST_TOOL_TIMEOUT_SECONDS` deadline), a "why" with a month missing, more than 5 price changes, or a clause the sentences don't word (fresh produce or a PP-07 Ramadan verdict in (c)); a stream then sends `fast` before the usual steps, and the span `orchestrator.fast` records the shape and why it fell back (`margin.fallback` `tool` or `template`), never the text.
- Conversations (D-041): turns are stored in Table Storage under the caller's `oid`, so only the owner can continue one; follow-ups are rewritten into a standalone question from the last 10 turns; a conversation can be continued for 7 days after its first turn. A turn has 230 seconds; past that it's a 502 and nothing is stored.

## Configuration

Names in [.env.example](.env.example). `ADAPTERS=azure|fake` (no default), `TENANT_ID`, `CLIENT_ID` (this app registration), `AZURE_CLIENT_ID` (its managed identity), `ALLOWED_CALLERS`, `DATA_AGENT_URL`, `DATA_AGENT_SCOPE`, `POLICY_AGENT_URL`, `POLICY_AGENT_SCOPE`, `ACTION_AGENT_URL`, `ACTION_AGENT_SCOPE`, `FOUNDRY_PROJECT_ENDPOINT`, `FOUNDRY_MODEL` (the router's, composer's and condenser's model, called with the managed identity), `TABLE_ENDPOINT`, `CONVERSATIONS_TABLE`, `ALLOWED_ORIGINS` (exact browser origins allowed to call `/chat` and `/warm`, comma-separated; CORS only, the token check still decides). Optional: `FAST_LANE` (`on` or `off`, off when unset or blank; anything else fails at start; infra sets `on`; fake mode never turns it on), with `PROPOSALS_API_URL` and `PROPOSALS_API_SCOPE` required when it is on (each URL with or without a trailing slash); `FAST_TOOL_TIMEOUT_SECONDS` (each fast tool call's deadline, token exchange included; a number of seconds above 0, default 10; anything else fails at start). `STREAM_SHUTDOWN_GRACE_SECONDS` (seconds an open stream may finish after SIGTERM; a non-negative number, default 25; infra sets 235, within the 240 s Container Apps termination grace; anything else fails at start).

## Run and test

```bash
uv sync
uv run pytest -q
ADAPTERS=fake uv run uvicorn --factory orchestrator.main:create_app --port 8000
```

How the identity flow works: [security model](https://github.com/margin-copilot/docs/blob/main/security-model.md).

## Deploy

A push to `main` runs the tests, publishes `ghcr.io/margin-copilot/orchestrator:sha-<commit>`, runs the evals gate on that commit, then deploys the image to the container app through GitHub OIDC (no stored Azure secret). The deploy waits up to 5 minutes for the new revision to be ready and serve all traffic, or fails while the old revision keeps serving, then checks that `POST /chat` without a token is 401 and that a preflight from the web origin (the first `https://` origin in the app's `ALLOWED_ORIGINS`) is allowed. Runs on `main` go one at a time: a push waits until the running one has finished, and a newer waiting run replaces an older waiting one, so the latest commit ends up live. Other branches and pull requests get no Azure token. Repository secrets: `AZURE_CLIENT_ID` (this repo's deploy identity, not the app setting of the same name), `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `AZURE_RESOURCE_GROUP`, `CONTAINER_APP_NAME`. The infra repo creates the app and the identity; how it all fits: [docs](https://github.com/margin-copilot/docs).

## License

MIT. See [LICENSE](LICENSE).
