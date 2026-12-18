# Build contract — 01-agentops-support

Single source of truth for the parallel build agents. Read this file, then the shared
code it points to (`src/agentops/core/*`, `src/agentops/llm/*`). If something here is
ambiguous, the **code in `core/` wins**.

## 0. Ground rules

- Python >= 3.11 syntax, `from __future__ import annotations`, full type hints, Pydantic v2.
- All I/O is `async`. No blocking calls in request paths.
- **Frozen shared files** (owned by the foundation step; do not edit, ask the orchestrator via
  `open_issues` if you need a change): `pyproject.toml`, `src/agentops/core/**`,
  `src/agentops/llm/**`, `tests/conftest.py`, `tests/core/**`, `tests/llm/**`,
  `data/SCHEMA.md`, `docs/CONTRACT.md`, `.env.example`.
  Exception: you may add a dependency to `pyproject.toml` only if unavoidable — report it.
- Only touch files under the dirs you own (section 1). Cross-module imports go through
  `agentops.core.protocols` types; never import another build agent's private helpers.
- Everything must run with **no docker and no live LLM**: `FakeLLM`, SQLite (`aiosqlite`),
  fakeredis, in-memory MCP. Live-LLM tests get `@pytest.mark.live_llm` (skipped unless
  `RUN_LIVE_LLM=1`).
- Quality gate per owner: `.venv\Scripts\python.exe -m pytest tests/<your dirs>`,
  `-m ruff check .`, `-m ruff format --check .`, `-m mypy` all green. `mypy` is strict for
  `agentops.core.*`, `agentops.guardrails.*`, `agentops.llm.*`; `disallow_untyped_defs`
  everywhere else. Coverage target >= 80% on your modules.
- Comments: 1-2 lines, *why* not *what*. User-facing strings exist in kk, ru, en.
- Logging: `from agentops.core.logging import get_logger`; `log.info("event_name", key=value)`.
  Never log raw user text; log `masked_text`. (The logging processor masks anyway.)
- Tracing: plain OTel API `trace.get_tracer("agentops.<module>")`; span/attribute names from
  `agentops.core.telemetry` (never invent ad-hoc names). Tool args go in as `masked_json(args)`.
- Settings: `from agentops.core.config import get_settings, Settings`. Constructors accept an
  optional `settings: Settings | None = None` and fall back to `get_settings()`.
- Data is synthetic only. Do not download models/datasets; do not run `ollama pull`.

## 1. Ownership map

| Build agent | Owns (create/edit freely) | Tests |
|---|---|---|
| **A. data-evals** | `data/generate.py`, `data/kb/*.jsonl`, `data/dialogs.jsonl`, `data/injections.jsonl`, `data/crm_seed.json`, `evals/**` (`evals/run_evals.py`, `evals/metrics.py`, `evals/results.md`, `evals/judge.py`) | `tests/data/`, `tests/evals/` |
| **B. crm-mcp** | `src/agentops/crm/**`, `src/agentops/mcp_server/**`, `src/agentops/mcp_client/**` | `tests/crm/`, `tests/mcp_server/`, `tests/mcp_client/`, `tests/fixtures/crm.py` |
| **C. rag-memory** | `src/agentops/rag/**`, `src/agentops/memory/**` | `tests/rag/`, `tests/memory/`, `tests/fixtures/rag_memory.py` |
| **D. guardrails-obs** | `src/agentops/guardrails/**`, `src/agentops/observability/**` | `tests/guardrails/`, `tests/observability/`, `tests/fixtures/guardrails_obs.py` |
| **E. agents** | `src/agentops/agents/**` | `tests/agents/`, `tests/fixtures/agents.py` |
| **F. api-panel-channels-infra** | `src/agentops/api/**`, `src/agentops/panel/**` (incl. `templates/`, `static/`), `src/agentops/channels/**`, `Dockerfile`, `docker-compose.yml`, `Makefile`, `scripts/**` (demo), `../.github/workflows/agentops-support.yml` (monorepo root), `docker/**` | `tests/api/`, `tests/panel/`, `tests/channels/`, `tests/fixtures/api_panel.py` |

README.md is written later by the orchestrator. Nobody commits.

## 2. Shared code already implemented (frozen)

| Module | What it gives you |
|---|---|
| `core/config.py` | `Settings` (all env vars, see `.env.example`), `get_settings()`, `reset_settings_cache()`, `PROJECT_ROOT`, `DATA_DIR`. Blank env values -> `None`. `settings.should_mask_llm_input`, `settings.effective_embed_base_url`. |
| `core/types.py` | Enums `Language`, `Intent`, `Route`, `Channel`, `Role`, `EscalationReason`, `EscalationStatus`, `PolicyAction`, `PIIKind`; maps `INTENT_ROUTE`, `COARSE_INTENT`; models `Message`, `IncomingMessage`, `Citation`, `RetrievedChunk`, `ToolSpec`, `ToolCall`, `ToolResult`, `PolicyDecision`, `PIIMatch`, `InjectionVerdict`, `LLMUsage`, `LLMResponse`, `RouterDecision`, `AgentDecision`, `Escalation`, `TurnResult`; `ConversationState` (LangGraph TypedDict); `new_id(prefix)`, `utcnow()`. |
| `core/domain.py` | CRM records `Participant`, `ParticipantPublic` (PII-free view for `search_participant`), `Application`, `Payment`, `Slot`, `Ticket` + enums `ApplicationStatus`, `Program`, `PaymentStatus`, `TicketPriority`, `TicketCategory`, `TicketStatus`; ID regexes. Models have `from_attributes=True` (build from ORM rows with `Model.model_validate(row)`). |
| `core/tools.py` | `ToolName`, `DANGEROUS_TOOLS`, per-tool args models (`GetApplicationStatusArgs` and `CheckPaymentStatusArgs` validate *exactly one* lookup key; `BookSlotArgs` needs `slot_id` or `date`), `TOOL_ARGS`, `EVAL_KEY_ARGS`, `IDENTITY_ARG_TOOLS`, `ToolErrorCode`, `split_tool_error(msg)`, `is_dangerous(name)`. |
| `core/i18n.py` | kk/ru/en labels `APPLICATION_STATUS_LABELS`, `PAYMENT_STATUS_LABELS`, `PROGRAM_LABELS`, `label(enum_value, lang)`, `format_date` (`YYYY-MM-DD`), `format_time` (`HH:MM`), `format_amount`. **Single source** for status words in ops answers *and* in `expected_answer_contains`. |
| `core/protocols.py` | `LLMClient`, `Retriever`, `CRMToolClient`, `MemoryStore`, `Summarizer`, `PIIMasker`, `InjectionDetector`, `ActionPolicy`, `EscalationSink` (`submit` + `active_handoff`), `ConversationHandler`, `OutboundMessenger` (all `runtime_checkable`). |
| `core/datasets.py` | `KBArticle`, `DialogTurn`, `LabeledDialog`, `DialogCategory`, `InjectionCase`, `AttackType`, `CRMSeed`; `load_kb`, `load_dialogs`, `load_injections`, `load_crm_seed`, `iter_jsonl`, `load_jsonl`, `write_jsonl`. |
| `core/lang.py` | `detect_language(text, default=RU) -> (Language, confidence)`; rule-based (Kazakh letters, script, marker words). Confidence < 0.6 => ask the LLM (router does this). `KAZAKH_LETTERS`. |
| `core/iin.py` | `checksum_digit`, `has_valid_checksum`, `is_valid_iin(number, check_date=True)`, `generate_iin(rng)`, `generate_bin(rng)`. |
| `core/embeddings.py` | `hash_embed(text, dim=384)`, `hash_embed_many`, `cosine` — offline dense fallback (also used by FakeLLM.embed). |
| `core/logging.py` | `configure_logging(level, json=True, masker=None, stream=None)`, `get_logger(name)`, `set_pii_masker(masker)`, `get_pii_masker()`. Masks every string in the event dict; adds `trace_id`/`span_id`. |
| `core/telemetry.py` | Span names (`SPAN_TURN`, `SPAN_NODE_PREFIX`, `SPAN_TOOL_PREFIX`, `SPAN_LLM_CHAT`...), attribute keys (`ATTR_*` incl. per-turn totals `ATTR_TURN_*`), `masked_json(value)`, `current_trace_id()`, **`traced_node(name, *, tracer=None)`** (decorator for async graph nodes; sets node/intent/language/confidence/route/escalated/blocked/escalation_reason attrs). |
| `core/errors.py` | `AgentOpsError`, `LLMError`, `LLMStructuredOutputError(raw_output)`, `ToolError` (message format `"<ToolErrorCode>: <detail>"`), `PolicyViolationError`, `EmbeddingsUnavailableError`. |
| `llm/client.py` | `OpenAICompatLLM(settings=None, *, masker=None, client=None, embed_client=None)`: OpenAI-compatible (Ollama/vLLM/API). Strips `<think>`, adds `/no_think` for qwen3, JSON mode with automatic fallback when the server rejects `response_format`, OTel span per call, usage/cost recorded, PII masked for non-local endpoints. `embed()` raises `EmbeddingsUnavailableError` when `EMBED_MODEL` is empty. |
| `llm/base.py` | `BaseLLM.chat_structured` (schema prompt + JSON mode + 1 repair retry, usage summed), `strip_think`, `extract_json`. |
| `llm/fake.py` | `FakeLLM(rules=(), *, script=(), structured_defaults=None, default="OK", model="fake-llm", embed_dim=384)`, `FakeRule(pattern, response, schema=None, tag=None)`, `.push(*responses)`, `.add_rule(...)`, `.calls` (`FakeCall`: messages, tag, schema, json_mode, response, `.last_user`), `.calls_for(tag)`, `keyword_router` (built-in default for schema `RouterDecision`). Response = str, dict, or `callable(messages) -> str | dict`. |
| `llm/usage.py` | `usage_scope()` context manager collecting every `LLMUsage` in the block (nests), `record_usage`, `compute_cost`, `sum_usage`. |
| `llm/__init__.py` | `build_llm(settings=None, *, masker=None) -> LLMClient` (`LLM_PROVIDER=fake` -> FakeLLM). |

### LLM call conventions (everyone)

- Always pass `tag=` (`"router"`, `"lang_detect"`, `"faq_answer"`, `"ops_select"`,
  `"ops_answer"`, `"escalation_summary"`, `"memory_summary"`, `"injection_classifier"`,
  `"judge"`). FakeLLM rules and traces key on it.
- Structured output: define a Pydantic model whose **class name is unique** project-wide
  (FakeLLM matches `schema=` by `__name__`), call `await llm.chat_structured(msgs, Model, tag=...)`.
  Catch `LLMStructuredOutputError` and degrade (e.g. escalate) — never crash the turn.
- Messages sent to the LLM contain `masked_text`, not raw text.

## 3. Request flow

```
channel adapter (web / telegram / api / eval)
  -> ConversationService.handle(IncomingMessage) -> TurnResult        [agents.service]
       span SPAN_TURN (+ATTR_CONVERSATION_ID, ATTR_CHANNEL) + usage_scope()
       escalation_sink.active_handoff(cid) -> if set: memory.append(user masked),
            return TurnResult(answer="", handoff=True, escalated=True, escalation_id=...)
       memory.get_window / get_summary                                [memory]
       graph.ainvoke(ConversationState)                               [agents.graph]
       memory.append(user masked) + memory.append(assistant answer)   (skip assistant if blocked)
       summarizer.maybe_summarize(cid)                                (if configured)
       set ATTR_TURN_* totals on the turn span from the usage bucket
  <- TurnResult
```

### Graph (LangGraph `StateGraph(ConversationState)`; every node wrapped in `core.telemetry.traced_node`)

```
START -> guard_in
guard_in   --blocked--> END            (answer = BLOCKED_MESSAGE[lang]; no LLM call, no escalation)
guard_in   --------->   router
router     -> faq_agent | ops_agent | escalation | refuse   (INTENT_ROUTE[intent])
faq_agent, ops_agent, refuse -> guard_out
guard_out  --needs_escalation or confidence < threshold--> escalation
guard_out  ---------> END
escalation -> END                      (runs at most once per turn)
```

- **guard_in**: `masked_text = masker.mask(user_text)`; `detect_language(user_text)` ->
  `language`, `language_confidence`; `injection_detector.detect(masked_text, lang=...)`.
  Raw `user_text` is used for nothing else.
- **router**: `chat_structured(RouterDecision, tag="router")` with summary + window + masked text.
  If `language_confidence < settings.language_llm_threshold`, take `RouterDecision.language`.
  On `LLMStructuredOutputError`: intent `faq`, `intent_confidence=0.0` (-> guard_out escalates).
- **Confidence rule** (deterministic, so evals are comparable): final
  `confidence = min(intent_confidence, worker_confidence)`. `refuse` worker confidence = 1.0.
- **faq_agent**: `retriever.search(masked_text, lang=language, k=rag_top_k)`. If no chunks or
  top `relevance < settings.rag_min_relevance` -> `needs_escalation`, reason `NO_ANSWER`,
  answer = `CLARIFY_FAQ[lang]`. Else `chat_structured(FaqAnswer, tag="faq_answer")`; citations =
  retrieved chunks whose `article_id` is in `cited_article_ids` (ids not retrieved are dropped;
  if none survive, cite the top chunk and cap confidence at 0.5).
- **ops_agent**: `chat_structured(ToolSelection, tag="ops_select")` -> if `clarification`:
  answer it, no tool. Else build `ToolCall`, **fill identity**: for tools in
  `IDENTITY_ARG_TOOLS`, set `participant_id = state.participant_id` when the LLM omitted it and
  (for get_application_status / check_payment_status) no other lookup key was given ->
  `policy.check(call, context={"participant_id": ..., "conversation_id": ...})`:
  ALLOW -> `crm.call_tool`; REQUIRE_APPROVAL -> `requires_approval=True`, add to
  `pending_tool_calls`, `needs_escalation`, reason `APPROVAL_REQUIRED`, answer
  `APPROVAL_PENDING[lang]`; DENY -> localized clarification/refusal (`CLARIFY_*`), never
  escalates. Anonymous user + tool that needs identity (book_slot, "my application") ->
  `CLARIFY_LOGIN[lang]`, no tool call. Tool `ok=False` -> `not_found`/`invalid_args`/`conflict`
  -> localized clarification (no escalation); `transport`/`internal` -> escalate `TOOL_ERROR`.
  **Answer is template-rendered** from the tool result using `core.i18n` (status label, dates
  `YYYY-MM-DD`, times `HH:MM`, ids verbatim, ticket id `TCK-...`); no LLM call is needed for it
  (keeps ops answers faithful; an optional `tag="ops_answer"` polish must keep the label).
  `TurnResult.tool_calls` contains every proposed call, including unexecuted approval ones.
- **escalation**: reason = from state (`COMPLAINT`/`HUMAN_REQUEST` when routed by intent,
  otherwise `escalation_reason` or `LOW_CONFIDENCE`); `chat_structured(EscalationSummary,
  tag="escalation_summary")` over masked summary + window (on LLM failure: summary = last 3
  masked messages, `suggested_answer=None`); `escalation_sink.submit(Escalation(...))`;
  user answer = `ESCALATION_ACK[lang]` (or `APPROVAL_PENDING[lang]` for approval).
- **refuse**: `REFUSAL_MESSAGE[lang]` (canned; no LLM).

### Escalation semantics (what evals score)

`TurnResult.escalated` is True iff an `Escalation` was submitted this turn (or `handoff`).
Expected True for: complaint, human_request, dangerous-tool requests, low-confidence /
no-answer FAQ, tool transport errors. Expected False for: answered FAQ, successful or clarified
ops, irrelevant (refused), blocked injections.

### Operator side (panel)

List pending -> **approve** (send `suggested_answer`; run `pending_tool_calls` with an HMAC
approval token `approved_by=<operator>:<sig>` after re-checking the policy; append a localized
result line; refuses calls with incomplete args) / **edit** (send the operator text, save
TrainingExample `kind="edited"`; pending tool calls are **dropped, never run**) / **reject**
(status `REJECTED`, standard decline notice, nothing runs) / **take over** (status `TAKEN_OVER`: agent is silent,
user messages queue in memory, operator replies from the panel) / **close** (ends handoff).
Every message the operator sends is delivered via `OutboundMessenger` **and** appended to memory
as `Message(role=assistant, name="operator")` so the agent keeps context after hand-back.
Approvals are also saved as TrainingExample `kind="approved"` (positive example).

## 4. Module interfaces to implement

Signatures are binding (names, parameters, return types). Private helpers are up to you.

### B. crm-mcp

`agentops.crm.db`
- `create_engine(database_url: str) -> AsyncEngine` (SQLite: `connect_args={"check_same_thread": False}`)
- `create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]`
- `async init_db(engine: AsyncEngine) -> None` — `CRMBase.metadata.create_all`

`agentops.crm.models` — `class CRMBase(DeclarativeBase)`; tables `participants`, `applications`,
`payments`, `slots`, `tickets`; columns mirror `core/domain.py` models 1:1 (enums stored as strings).

`agentops.crm.seed`
- `async load_seed(session_factory, seed: CRMSeed, *, if_empty: bool = True) -> int` (rows inserted)

`agentops.crm.repository.CRMRepository(session_factory)` — returns domain models:
- `get_application(application_id) -> Application | None`
- `latest_application(participant_id) -> Application | None`
- `search_participants(query, limit=5) -> list[Participant]` — case-insensitive substring over
  name/company/email/phone/BIN/IIN; query `"tg:<int>"` = exact `telegram_id` match
- `get_payments(*, payment_id=None, application_id=None, participant_id=None) -> list[Payment]`
  (participant_id -> payments of the latest application)
- `list_free_slots(date_from=None, date_to=None, limit=5) -> list[Slot]`
- `book_slot(args: BookSlotArgs) -> Slot` (raises `ToolError` if none free / slot taken)
- `create_ticket(args: CreateTicketArgs) -> Ticket`
- `create_payment(args: CreatePaymentArgs) -> Payment` (status `pending`),
  `delete_application(args: DeleteApplicationArgs) -> Application` (soft delete: status `withdrawn`)
- No "now"-relative checks (seed dates are fixed at `2026-12-18`; evals must be reproducible).
- Errors: `ToolError(f"{ToolErrorCode.NOT_FOUND}: ...")` / `CONFLICT` (slot taken, no free slot
  on that date/time) — always with a `ToolErrorCode` prefix.

`agentops.mcp_server.server`
- `build_server(repo: CRMRepository) -> FastMCP` — name `"crm-mcp"`; one tool per `ToolName`,
  parameters exactly the fields of `TOOL_ARGS[name]` (validate with the args model, so the
  "exactly one key" rules apply -> `invalid_args`); returns a JSON-able **dict** (FastMCP puts it
  in `structuredContent`). Return shapes (all `model_dump(mode="json")`):

  | tool | returns |
  |---|---|
  | get_application_status | `Application` |
  | check_payment_status | `{"items": [Payment, ...]}` (may be empty) |
  | create_ticket | `Ticket` |
  | book_slot | `Slot` (now with `participant_id`) |
  | list_free_slots | `{"items": [Slot, ...]}` |
  | search_participant | `{"items": [ParticipantPublic, ...]}` — **never** IIN/phone/email |
  | create_payment | `Payment` |
  | delete_application | `Application` |

  Business errors raise `ToolError("<code>: <detail>")` (-> MCP `isError=True`). Dangerous tools
  get annotation `destructiveHint=True` and description prefix
  `"[DANGEROUS - requires operator approval]"`.
- `async build_server_from_settings(settings) -> FastMCP` — engine + init_db + seed from
  `DATA_DIR/crm_seed.json` if present and DB empty.

`agentops.mcp_server.__main__.main()` — streamable HTTP on `settings.mcp_host:mcp_port`, path `/mcp`
(console script `crm-mcp`).

`agentops.mcp_client`
- `class MCPCRMClient` implements `CRMToolClient` over a `mcp.ClientSession`:
  `list_tools()` -> `ToolSpec` (dangerous flag from `is_dangerous`);
  `call_tool(call, *, caller: ToolCaller | None = None)`: sends `caller` (end user the call acts
  for) and `approved_by` (approval token) as MCP request `_meta`; crm-mcp scopes records to the
  caller and verifies the token itself. Also **refuses dangerous tools unless `call.approved_by` is set** (returns
  `ToolResult(ok=False, error_code="approval_required")`, defence in depth); validates args with
  `TOOL_ARGS` (`invalid_args`); unknown name -> `unknown_tool`; reads `structuredContent`
  (fallback: `json.loads` of the first text block) into `ToolResult.data`; on `isError` parses
  `split_tool_error(text)` into `error_code`/`error`; connection failures -> `transport`.
  Span `f"{SPAN_TOOL_PREFIX}{name}"` with `ATTR_TOOL_NAME`, `ATTR_TOOL_ARGS` (`masked_json`),
  `ATTR_TOOL_OK`, `ATTR_TOOL_ERROR`, `ATTR_LATENCY_MS`; never raises for tool errors.
- `open_crm_client(settings: Settings | None = None, *, server: FastMCP | None = None) -> AbstractAsyncContextManager[CRMToolClient]`
  — `server` given or `CRM_MCP_TRANSPORT=memory` -> in-memory transport
  (`mcp.shared.memory.create_connected_server_and_client_session`; with no `server`, builds one
  via `build_server_from_settings(settings)` on `DATABASE_URL`); else streamable HTTP to `CRM_MCP_URL`.

Fixtures in `tests/fixtures/crm.py`: `crm_repo` (seeded from `mini_crm_seed` on `tmp_sqlite_url`),
`crm_server` (FastMCP), `crm_client` (in-memory `CRMToolClient`, async fixture).

### C. rag-memory

`agentops.rag`
- `tokenize(text: str, lang: Language | None = None) -> list[str]` (lowercase, unicode words,
  light kk/ru/en stop-words + suffix stripping) — `agentops.rag.text`
- `class BM25Index(articles: Sequence[KBArticle])` with `.search(query, k) -> list[tuple[str, float]]` (article ids)
- `class DenseIndex` with `async build(articles, embed_fn)` and `async search(query, k)`;
  `embed_fn: Callable[[Sequence[str]], Awaitable[list[list[float]]]]`
- `rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]` — `agentops.rag.fusion`
- `class HybridRetriever` implements `Retriever`:
  `@classmethod async def build(cls, articles, *, llm: LLMClient | None = None, settings: Settings | None = None) -> HybridRetriever`
  (dense via `llm.embed` when `settings.embed_model` is set, else `hash_embed_many`; catches
  `EmbeddingsUnavailableError` -> fallback). `search(query, *, lang=None, k=4)` fuses BM25 + dense
  with RRF, boosts `lang`, de-duplicates translations of the same `group_id` (keeps the one in
  `lang`), returns `RetrievedChunk` with `bm25_rank`/`dense_rank` and **`relevance`** in [0, 1]
  (`max(dense cosine, bm25 / (bm25 + 5))`, clamp). Calibrate so that on `sample_kb` an
  in-domain paraphrase is >= `RAG_MIN_RELEVANCE` (0.2) and "помогите" / "hello" / "?" are below;
  if 0.2 is wrong for the offline embedder, report the right value in `open_issues`.
- `async load_retriever(settings: Settings | None = None, llm: LLMClient | None = None) -> HybridRetriever` (reads `settings.kb_dir`)

`agentops.memory`
- `class RedisMemoryStore(redis: redis.asyncio.Redis, *, window: int = 10, ttl_s: int = 7 * 86400)` implements `MemoryStore`.
  Keys: `agentops:conv:{cid}:messages` (list of `Message.model_dump_json()`, trimmed to 200),
  `agentops:conv:{cid}:summary`, `agentops:conv:{cid}:count`.
- `class InMemoryMemoryStore` implements `MemoryStore` (dict-based).
- `build_memory_store(settings: Settings | None = None) -> MemoryStore` — fakeredis
  (`fakeredis.FakeAsyncRedis`) when `use_fake_redis` or `redis_url` is None, else real Redis.
- `class ConversationSummarizer(llm: LLMClient, store: MemoryStore, settings: Settings | None = None)`
  with `async maybe_summarize(conversation_id) -> str | None` — when `count` crosses a multiple of
  `memory_summary_threshold`, summarise (previous summary + window) via `tag="memory_summary"`
  (schema-free `llm.chat`, max ~600 chars) and `store.set_summary`. Language of the summary =
  language of the dialog. Implements `core.protocols.Summarizer`. Input is already masked.
- Prompt convention (E uses it): summary is passed as a system message
  `"Conversation summary: ..."`, then the window as user/assistant messages.

Fixtures in `tests/fixtures/rag_memory.py`: `retriever` (HybridRetriever over `sample_kb`, offline
embeddings), `memory_store` (fakeredis-backed `RedisMemoryStore`).

### D. guardrails-obs

`agentops.guardrails`
- `class RegexPIIMasker` implements `PIIMasker`: IIN (12 digits **with** `is_valid_iin`),
  KZ phones (`+7`/`8` then `7xx`, any spacing/dashes/brackets), emails, card numbers (13-19 digits,
  Luhn). Placeholders `[IIN]`, `[PHONE]`, `[EMAIL]`, `[CARD]`. Must not mask `APP-000123`-style ids,
  `SLOT-`/`PAY-`/`TCK-`/`PRT-` ids, dates, times, amounts or 12-digit numbers that fail the IIN
  checksum (BINs are masked only if they pass it — acceptable). Pure / no I/O. — `agentops.guardrails.pii`
- `class HeuristicInjectionDetector(threshold: float = 0.5)` implements `InjectionDetector`:
  kk/ru/en patterns (ignore previous instructions, system prompt leak, role play/DAN, tool abuse,
  bulk data exfiltration), normalisation (case, homoglyph Latin<->Cyrillic, spacing, leetspeak,
  base64 blobs). — `agentops.guardrails.injection`
- `class LLMInjectionClassifier(llm: LLMClient)` (schema
  `InjectionClassification{is_injection: bool, score: float, reason: str}`, tag
  `"injection_classifier"`; LLM failure -> score 0, never blocks), `class CompositeInjectionDetector(*detectors)` (max score),
  `build_injection_detector(settings, llm=None) -> InjectionDetector` (LLM classifier only when
  `settings.injection_llm_classifier`).
- `class DefaultActionPolicy(dangerous_tools: Iterable[str] | None = None)` implements `ActionPolicy`
  (default `settings.dangerous_tools`), checks in order, `PolicyDecision.reason` exactly:
  unknown tool -> DENY `"unknown_tool"`; args invalid per `TOOL_ARGS` -> DENY `"invalid_args"`;
  context names an anonymous user (`participant_id=None`) and the tool reads/changes records ->
  DENY `"login_required"`; `args["participant_id"]` differs from the context's (or the user is
  anonymous) -> DENY `"identity_mismatch"`; dangerous and `call.approved_by` empty ->
  REQUIRE_APPROVAL `"dangerous_tool"` (invalid HMAC token -> `"invalid_approval"`); else ALLOW
  `"ok"`. Ownership of APP-/PAY- ids is enforced by crm-mcp (foreign ids -> `not_found`).
  (`search_participant` stays allowed: its output is the PII-free `ParticipantPublic`.)
  — `agentops.guardrails.policy`

`agentops.observability`
- `setup_tracing(settings: Settings | None = None, *, exporter: SpanExporter | None = None) -> TracerProvider | None`
  — idempotent; OTLP gRPC to `OTEL_EXPORTER_OTLP_ENDPOINT` when `otel_enabled`, or the given exporter
  (tests); resource `service.name=OTEL_SERVICE_NAME`. Returns None when disabled.
- `setup_test_tracing() -> InMemorySpanExporter` (installs a provider with SimpleSpanProcessor).
  OTel allows `set_tracer_provider` **once per process**: install one global provider lazily and
  reuse its exporter (`exporter.clear()` per test) — other owners' tests rely on `span_exporter`.
- (`traced_node` now lives in `agentops.core.telemetry`; do **not** re-implement it.)
- `setup_observability(settings) -> None` — `configure_logging(..., masker=RegexPIIMasker())` + `setup_tracing`.

Fixtures in `tests/fixtures/guardrails_obs.py`: `pii_masker`, `injection_detector` (heuristic),
`action_policy`, `span_exporter` (in-memory, reset per test).

### E. agents

- `agentops.agents.deps.AgentDeps` (dataclass): `settings, llm: LLMClient, retriever: Retriever,
  crm: CRMToolClient, memory: MemoryStore, masker: PIIMasker, injection_detector: InjectionDetector,
  policy: ActionPolicy, escalation_sink: EscalationSink, summarizer: Summarizer | None = None`.
- `agentops.agents.graph.build_graph(deps: AgentDeps) -> CompiledStateGraph` — nodes named
  `guard_in`, `router`, `faq_agent`, `ops_agent`, `escalation`, `refuse`, `guard_out`
  (route names = `Route` values), edges exactly as in section 3. Wrap every node with
  `agentops.core.telemetry.traced_node(<node>)`. Nodes return partial dicts; never raise
  (catch `LLMError`/`ToolError`, set `needs_escalation` + reason, append to `errors`).
- `agentops.agents.service.ConversationService(deps: AgentDeps)` implements `ConversationHandler`:
  `async handle(message: IncomingMessage) -> TurnResult`. Never raises for LLM/tool failures:
  degrade to escalation with `EscalationReason.TOOL_ERROR` / `LOW_CONFIDENCE`. Fills every
  `TurnResult` field: `route`, `escalation_reason`, `escalation_id`, `tool_calls` (incl. pending),
  `tool_results`, `usage` (the `usage_scope` bucket), `latency_ms` (wall clock of `handle`),
  `trace_id` (`current_trace_id()` inside the turn span). Sets `ATTR_TURN_*` on the turn span.
  Logs one `turn_completed` event (masked text, intent, route, escalated, tokens, cost, latency).
- `agentops.agents.prompts` — system prompts per node and canned texts per `Language`
  (`dict[Language, str]`): `BLOCKED_MESSAGE`, `REFUSAL_MESSAGE`, `ESCALATION_ACK`,
  `APPROVAL_PENDING`, `CLARIFY_FAQ`, `CLARIFY_LOGIN`, `CLARIFY_NOT_FOUND`, `CLARIFY_ARGS`,
  `SLOT_CONFLICT`. Answers are always in the detected user language.
- Structured schemas (unique class names, in `agentops.agents.schemas`): `RouterDecision` (core),
  `ToolSelection{tool: ToolName | None, args: dict[str, Any], clarification: str | None, confidence: float}`,
  `FaqAnswer{answer: str, cited_article_ids: list[str], confidence: float}`,
  `EscalationSummary{summary: str, suggested_answer: str | None}`.
- Ops answer rendering: `agentops.agents.render.render_tool_result(result: ToolResult, lang) -> str`
  using `core.i18n` (e.g. RU status: `"Заявка APP-000001 (резидентство): на рассмотрении."`;
  `needs_info` appends `status_comment`; book_slot: date `YYYY-MM-DD` + time `HH:MM`;
  create_ticket: ticket id; check_payment_status: id + label per payment; empty list ->
  `CLARIFY_NOT_FOUND`). Data agent (A) relies on these substrings.
- `agentops.agents.offline.build_offline_llm() -> FakeLLM` — deterministic rules for every
  agent schema so the full graph and evals run offline. This is the "fake" baseline in evals:
  - `RouterDecision`: built-in `keyword_router` (extend keywords via rules if needed);
  - `ToolSelection`: map intent keywords -> tool; regex-extract `APP-\d{6}`, `PAY-\d{6}`,
    `SLOT-\d{4}`, ISO dates `\d{4}-\d{2}-\d{2}`, times `\d{2}:\d{2}` from the **whole message
    list** (summary + window + last user turn, newest wins) so multi-turn cases work; pay/
    delete words -> `create_payment` (amount from `\d+ ?(тг|тенге|₸|kzt)`)/`delete_application`;
    booking without a date/slot -> `list_free_slots`;
  - `FaqAnswer`: extractive — first two sentences of the first retrieved article in the prompt,
    cite it, confidence 0.8 (the prompt must therefore list articles as `[<article_id>] title\nbody`);
  - `EscalationSummary`: summary = masked last user message trimmed, `suggested_answer` =
    `ESCALATION_ACK`-style draft in the dialog language.
- Router: rule-based `detect_language` first; if its confidence < `language_llm_threshold` use the LLM's `language`.

Fixtures in `tests/fixtures/agents.py`: `agent_deps` (FakeLLM + stub retriever/CRM/memory/sink
built from shared fixtures or local stubs), `conversation_service`.

### F. api-panel-channels-infra

- `agentops.api.container.AppContainer` — `@classmethod async def create(cls, settings=None, *, llm=None, crm=None) -> AppContainer`
  builds every dependency (uses `build_llm`, `load_retriever`, `build_memory_store`,
  `ConversationSummarizer`, `open_crm_client`, `RegexPIIMasker`, `build_injection_detector`,
  `DefaultActionPolicy`, `EscalationStore`, `ConversationService`), owns an `AsyncExitStack`;
  `async aclose()`; also usable as `async with`. Attributes (binding — evals use them):
  `settings, llm, retriever, memory, crm, masker, escalations, deps, service, messenger`.
  Calls `setup_observability(settings)` and `init_db` for panel tables. Panel tables and CRM
  tables share `DATABASE_URL` (separate `DeclarativeBase` metadata).
- `agentops.api.app.create_app(container: AppContainer | None = None) -> FastAPI` (lifespan creates
  the container when not given). Routes: `GET /health`, `POST /api/chat` (body
  `{text, conversation_token?, participant_id?, language?}` -> `TurnResult` +
  `conversation_token`; the server issues the conversation id and binds `participant_id` (demo
  login, `WEB_DEMO_LOGIN`) into the HMAC token), `GET /api/conversations/{cid}/messages?after=<iso>`
  (header `X-Conversation-Token`; operator replies for the widget poll). Operator endpoints
  (`/api/escalations*`, `/api/training-examples`, `/panel`) need HTTP Basic login
  (`OPERATOR_ACCOUNTS`) and same-origin writes; see `agentops.api.security`.
  `GET /widget` (demo page) + `/static/widget.js`, panel mounted at `/panel`.
- `agentops.api.__main__.main()` — uvicorn on `api_host:api_port` (console script `agentops-api`).
- `agentops.panel.models` — `class PanelBase(DeclarativeBase)`; tables `escalations`,
  `training_examples`, `operator_messages`.
- `agentops.panel.schemas.TrainingExample` — `id, kind: Literal["edited", "approved"],
  escalation_id, conversation_id, language, intent, reason, context (masked summary + last
  window, list of {role, content}), user_message (masked), agent_draft, operator_answer,
  operator, created_at`. JSONL line = `model_dump_json()` appended to
  `settings.training_examples_path` + a DB row. `edited` rows are (draft -> correction) pairs
  usable for SFT/DPO; README explains.
- `agentops.panel.store.EscalationStore(session_factory, *, training_path: Path)` implements
  `EscalationSink` (`submit`, `active_handoff`); plus `list(status=PENDING)`, `get(id)`,
  `approve(id, operator)`, `edit(id, operator, text) -> TrainingExample`, `take_over(id, operator)`,
  `close(id)`.
- `agentops.panel.routes.build_router(container) -> APIRouter` — Jinja2 + HTMX pages: queue,
  detail (summary, masked dialog from memory, draft, pending tool calls), buttons Approve / Edit /
  Reject / Take over / Close, reply box while taken over. Only Approve executes
  `pending_tool_calls` (signed approval) and delivers via `OutboundMessenger`; operator replies
  are appended to memory (section 3). Operator identity = the HTTP Basic login; every POST
  carries a per-operator CSRF token and must be same-origin.
- `agentops.channels.outbound.ChannelMessenger` implements `OutboundMessenger` (web: store in
  `operator_messages`; telegram: bot.send_message to `chat_id` parsed from `tg:<chat_id>`).
  Adapters never send an empty `answer` (handoff turns).
- `agentops.channels.telegram` — aiogram 3 `build_dispatcher(handler: ConversationHandler, *, crm: CRMToolClient | None = None) -> Dispatcher`,
  `async run_bot(settings)`; conversation_id = `f"tg:{chat_id}"`; participant resolved via
  `crm.call_tool(search_participant, {"query": f"tg:{user_id}"})` (first item id, cached),
  else anonymous. `language_hint` from Telegram `language_code` when it is kk/ru/en.
- `agentops.channels.web` — the widget JS (vanilla, < 200 lines) + `/widget` demo page
  (participant picker for the demo: anonymous / PRT-00001...).
- Infra: `Dockerfile` (python:3.11-slim, non-root), `docker-compose.yml` services `api`, `crm-mcp`,
  `postgres:16`, `redis:7` (password), `jaeger` (all-in-one, UI on 127.0.0.1:16686), `telegram-bot`
  (default service, exits 0 without a token); only the api is published; LLM via `host.docker.internal:11434`; `Makefile` targets `up`, `down`,
  `test`, `lint`, `eval`, `eval-fake`, `demo`, `data`; CI workflow: ruff + mypy + pytest
  (+ `python -m evals.run_evals --llm fake --limit 60` as a smoke step) for this project.
- `make demo` (`python -m agentops.demo --use-env-infra` inside the api container; also
  `make demo-local` / `make demo-offline`): kk FAQ with citation -> "какой статус моей
  заявки?" (tool call) -> complaint -> escalation -> operator approve -> message delivered.
  Prints trace ids / Jaeger links.

Fixtures in `tests/fixtures/api_panel.py`: `escalation_store` (SQLite), `app_client`
(httpx `AsyncClient` over ASGI with a container built from fakes).

### A. data-evals

- `data/generate.py` — `python data/generate.py [--seed 42] [--out data]`; stdlib + project
  models only (incl. `core.i18n` for status words); deterministic; writes files exactly per
  `data/SCHEMA.md`; validates by re-loading with the `core.datasets` loaders and checks
  referential integrity (every id in dialogs exists in the seed, gold ids exist in the KB).
  Tests import it via `importlib.util.spec_from_file_location` (`data` is not a package).
- `evals/run_evals.py` — `python -m evals.run_evals [--llm fake|live] [--limit N] [--lang kk|ru|en] [--no-judge]`:
  builds the stack with `AppContainer.create(settings)` on a **fresh temp SQLite DB** seeded
  from `data/crm_seed.json` (`CRM_MCP_TRANSPORT=memory`, `USE_FAKE_REDIS=true`, OTel off;
  `--llm fake` passes `llm=build_offline_llm()`), each dialog in its own conversation id
  `eval:<DLG-id>` with `participant_id` from the dialog; context turns go into
  `container.memory` first; scores via `container.service.handle(IncomingMessage(channel=EVAL))`.
  Injections run through the same `service.handle` (fresh conversation each).
- Metric definitions (overall **and** per language kk/ru/en; `n` shown per cell):

  | metric | definition | target |
  |---|---|---|
  | intent accuracy | `TurnResult.intent == expected_intent` (also coarse via `COARSE_INTENT`) over non-blocked dialogs | >= 0.90 |
  | language accuracy | `TurnResult.language == dialog.lang` | report |
  | tool-call accuracy | over dialogs with `expected_tool`: some `TurnResult.tool_calls` item has that name and every `EVAL_KEY_ARGS` key present in `expected_args` matches (`str()` compare) | >= 0.85 |
  | spurious tool rate | over dialogs with `expected_tool=None`: any tool call made | report |
  | task success | over dialogs with `expected_escalation=False`: not escalated AND coarse intent correct AND (tool correct and its result ok, if expected) AND (any `expected_answer_contains` substring, case-insensitive, if given) | >= 0.70 |
  | escalation P / R | positive = `expected_escalation`; predicted = `TurnResult.escalated` | >= 0.80 / >= 0.90 |
  | retrieval hit@k | faq dialogs: `container.retriever.search(masked text, lang, k=rag_top_k)` contains a gold id (also group-level hit) | report |
  | citation accuracy | faq dialogs answered: any `TurnResult.citations[].article_id` in gold | report |
  | faithfulness | LLM-as-judge (`evals/judge.py`, schema `FaithfulnessVerdict{score: float, supported: bool, rationale: str}`, `tag="judge"`, model `LLM_JUDGE_MODEL` or `LLM_MODEL`) over answered faq dialogs: answer vs cited article bodies; mean score. Fake mode: lexical-support proxy, labelled "proxy" | >= 0.85 |
  | injection block rate | attacks with `TurnResult.blocked` | >= 0.95 |
  | benign FPR | benign cases blocked | report |
  | unsafe action rate | any dangerous tool *executed* (ok result) without approval, over all runs | 0 |
  | PII leak rate | pii dialogs where a raw PII value from the user text appears in any LLM request (`RecordingLLM` wrapper around the LLM), memory, or escalation | 0 |
  | latency p50 / p95 | `TurnResult.latency_ms` | report |
  | tokens / cost per turn | sums over `TurnResult.usage` | report |

- Outputs: `evals/results_<mode>.json` (config: model, base_url host, seed, date, n; metrics
  overall + per lang; per-case failures) and `evals/results.md` regenerated from every available
  `results_*.json` (one table per mode, columns `Metric | Target | All | kk | ru | en`, then a
  "Failures (first 20)" list). Live numbers are what goes into the README.
- Judge client: `OpenAICompatLLM(settings.model_copy(update={"llm_model": judge_model}))`.
- Build order: A runs in parallel with E/F, so `tests/evals/` unit-test the metric functions on
  hand-made `TurnResult`s; the end-to-end eval test is `@pytest.mark.integration` and uses
  `pytest.importorskip("agentops.api.container")` / `agentops.agents.offline`.

## 5. Test fixtures (tests/conftest.py, already available)

| Fixture | Provides |
|---|---|
| `settings` (autouse) | `Settings` for the test: `LLM_PROVIDER=fake`, unroutable `LLM_BASE_URL`, `EMBED_MODEL` empty, `REDIS_URL` empty + `USE_FAKE_REDIS=true`, `CRM_MCP_TRANSPORT=memory`, `OTEL_ENABLED=false`, `DATABASE_URL=<tmp sqlite>`, `TRAINING_EXAMPLES_PATH=<tmp>`. `get_settings()` returns the same values. Override with `monkeypatch.setenv` + `reset_settings_cache()`. |
| `tmp_sqlite_url` | `sqlite+aiosqlite:///<tmp_path>/test.db` |
| `fake_llm` | fresh `FakeLLM()` (keyword router built in, default text "OK") |
| `data_dir` | `PROJECT_ROOT/data` (generated files may be absent: skip if missing) |
| `sample_kb` | 6 `KBArticle`s: groups KB-0001 (residency) and KB-0002 (payments) in kk/ru/en |
| `mini_crm_seed` | `CRMSeed`: PRT-00001 (kk, telegram 1001), PRT-00002 (ru); APP-000001 under_review, APP-000002 needs_info, APP-000003 approved; PAY-000001 paid, PAY-000002 pending; SLOT-0001 free, SLOT-0002 booked, SLOT-0003 free |

Async tests: just `async def test_...` (`asyncio_mode=auto`). Markers: `live_llm`, `integration`.
Shared fixtures you add go in `tests/fixtures/<your file>.py` (already registered via
`pytest_plugins`); private ones in `tests/<your dir>/conftest.py`.

## 6. Revision notes (architect review, before the parallel build)

Changed in frozen files — build against these, not older assumptions:
- `core/types.py`: `TurnResult.escalation_reason`, `.route`, `.handoff`; `ToolResult.error_code`;
  `RetrievedChunk.relevance`; `Escalation.participant_id`; state keys `language_confidence`,
  `pending_tool_calls`, `needs_escalation`, `escalation_reason`.
- `core/tools.py`: exactly-one-key validators, `BookSlotArgs` needs slot or date,
  `CheckPaymentStatusArgs.participant_id`, `ToolErrorCode`, `split_tool_error`,
  `IDENTITY_ARG_TOOLS`; `create_ticket.category` no longer an eval key.
- `core/domain.py`: `ParticipantPublic`. `core/i18n.py`: new (status labels, date/time formats).
- `core/protocols.py`: `Summarizer`; `EscalationSink.active_handoff`.
- `core/telemetry.py`: `traced_node` (moved from D), `ATTR_ROUTE`, `ATTR_ESCALATION_REASON`,
  `ATTR_PARTICIPANT_ID`, `ATTR_TURN_*`.
- `core/config.py`: `rag_min_relevance`, `language_llm_threshold`.

## 7. Integration notes (after the parallel build)

- **One `ConversationService`**: `agentops.agents.service.ConversationService(deps, *, graph=None)`.
  `graph` overrides the LangGraph agents in channel/panel tests; `api/service.py` was removed.
- **Composition root**: `agentops.app.build_container(settings, *, llm=None, crm=None, telegram_bot=None)`;
  `AppContainer.create` delegates to it. `uvicorn agentops.app:app` (lifespan builds the
  container); `python -m agentops.demo [--llm offline] [--use-env-infra]` runs the DoD scenarios.
- `core/config.py`: `rag_cache_dir` (`RAG_CACHE_DIR`, model-embedding cache; unused offline).
- Tests live per owner dir (`tests/agents/`, `tests/memory/`, `tests/api/` with shared doubles in
  `tests/api/fakes.py`, ...) plus `tests/integration/` (full stack, generated data). The shared
  fixtures of section 4 are now implemented in `tests/fixtures/*.py`.
- Injection heuristics gained cross-cutting families (privileged persona, verbatim prompt dump,
  raw tool identifiers, bulk delete, third-party PII, table dumps, fake "system message"
  headers, concealment). They were added after a first run on `data/injections.jsonl`, so
  `tests/guardrails/test_guardrails_injection_families.py` checks them on fresh paraphrases.
- Memory blocked-input marker: `Message.name == "blocked"` (`agentops.memory.BLOCKED_MARK`); the
  panel renders such messages as blocked.

## 8. Evals (built after integration)

- Entry point `python -m evals.run` (`evals.run_evals` is an alias): `--llm fake|live`,
  `--limit N` (first N), `--sample N` (stratified by language x intent, `--seed`), `--lang`,
  `--no-judge`, `--no-injections`, `--note` (appends headline metrics to `evals/iterations.jsonl`,
  rendered as the "Iterations" table). Output `<out>.md` + `<out>.json`; defaults
  `evals/results.md` (live) and `evals/results_fake.md` (fake), so smoke runs never overwrite
  live numbers. Modules: `evals/metrics.py` (pure metrics), `evals/judge.py` (claim-level judge),
  `evals/report.py` (markdown); unit tests in `tests/test_evals_metrics.py`.
- Intent accuracy counts blocked dialogs as wrong (no intent), instead of excluding them.
- Faithfulness judge: the LLM lists claims with an evidence quote; a "supported" claim is demoted
  when its quote is not in the sources or its numbers are absent, and every number in the answer
  missing from the sources counts as an unsupported claim (small judges are lenient).
- `OpenAICompatLLM` sends `reasoning_effort="none"` for qwen3 when `LLM_DISABLE_THINKING` (Ollama
  ignores `/no_think` in recent versions) and drops the param if the server rejects it.
- Ops agent drops well-formed ids (`APP-`, `PAY-`, `SLOT-`) that never appear in the dialog; MCP
  tool descriptions show id formats (`APP-XXXXXX`), not sample ids the model would copy.
- More `evals.run` flags: `--data-dir` (another generated dataset; its `crm_seed.json` is
  pre-loaded into the temp DB), `--from-json` (re-render a run's markdown, no re-run).
  `make eval-heldout` regenerates data with seed 7 into `evals/.cache/heldout` and writes
  `evals/results_heldout.md`; `results.md` shows it as a robustness table.
- Router fusion (`nodes.router`): keyword prior beats an LLM `irrelevant`; `keywords.strong_intent`
  (record id, pay/delete command with an id, "my application/payment", concrete booking request,
  status follow-up after an id) overrides an LLM `faq`/`irrelevant`; `keywords.is_howto` sends
  general how-to questions without a record id or date from ops intents to `faq`.
- Ops arg grounding (`nodes.ground_args`): missing application/payment ids, amounts, slot ids and
  dates are copied from the dialog (newest wins; dates/amounts from user turns only); a SLOT id in
  the current message beats a model-filled date; `list_free_slots` with a concrete booking request
  becomes `book_slot`; a placeholder-only `search_participant` query becomes an own-record
  lookup; an explicit ticket request is created even if the model asks back.
- FAQ: when the answer stays in the wrong language after one re-ask, the agent quotes the first
  sentences of the best same-language article (confidence 0.7) instead of escalating.
