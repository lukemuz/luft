# Changelog

All notable changes to this project will be documented in this file.

The format is loosely based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Added

- `web.Config.Transport`: an optional `http.RoundTripper` used for every
  `web_fetch` request. Callers can pass a transport whose dialer refuses
  private, loopback or link-local addresses to guard against SSRF when the
  model chooses the URL. Nil keeps `http.DefaultTransport`.
- CLI: an `implement` subagent — a clone of the main agent with the full editing
  toolset (read, `str_replace`/`multi_edit`, bash, batch, todo, web) that carries
  one well-scoped change to completion in its own isolated context and returns a
  summary, keeping its edit/test churn out of the orchestrator's context. It is
  deliberately non-recursive (no subagents of its own) and its edits/commands flow
  through the same approval prompt as the main agent. Disable with `-no-implement`;
  `-no-subagents` disables explore, plan, and implement.
- CLI: subagent **model tiers**. Subagents share three classes — `powerful`,
  `medium`, `ultrafast` — set via `-model-powerful` / `-model-medium` /
  `-model-ultrafast` (env `LUFT_MODEL_*`). Each subagent has a default tier
  (explore→ultrafast, plan→powerful, implement→medium) and the calling model can
  request a different tier per call via a new optional `tier` argument on each
  subagent tool — escalating a hard task or dropping a trivial one. The chosen
  tier shows on the tool-result line. Defaults: powerful = `z-ai/glm-5.2`,
  medium = `x-ai/grok-4.3`, ultrafast = `openai/gpt-oss-120b:nitro` (the `:nitro`
  suffix is OpenRouter's native throughput routing, which lands on Cerebras for
  this model). `subagent.Config` gained `Tiers []subagent.Tier` + `DefaultTier`.

### Changed

- All subagents (explore, plan, implement) now run through the `Agent` block
  instead of calling `Loop` directly, so each gets the same in-loop context
  trimming and summarization the main agent has — a long subagent run is
  summarized in place rather than risking its context window. `subagent.Config`
  gained an optional `Context luft.ContextManager` field for this.
- CLI: the per-subagent model flags `-explore-model` / `-plan-model` /
  `-implement-model` are replaced by the three shared tier flags above.

### Fixed

- Bash no longer dies opaquely when the shell can't launch. A hardcoded
  `/bin/sh` that doesn't exist (minimal containers, Nix, some sandboxes), a
  missing working dir, or a blocked exec made `c.Run()` fail before running
  anything, and the tool reported a bare `exit=-1` with empty output — every
  command, undiagnosable. The real OS error is now surfaced in the result, the
  shell is auto-resolved (`/bin/sh`, then `sh`/`bash` on PATH, then `$SHELL`)
  via new `bash.Config.Shell`, overridable with `-shell` / `LUFT_SHELL`, and the
  startup banner shows the resolved shell.
- Bash failures are no longer silent. The bash tool always returned success with
  the exit code buried in an `[exit=N]` header, so a failed command (e.g. an `rm`
  that hit a permission error) rendered as a green ✓ and a weaker model would
  miss it and loop. New `bash.Config.ReportExitError` returns a non-zero exit or
  timeout as a tool error (full output preserved) so the CLI shows ✗ and the
  model can't overlook it; the luft CLI enables it for the main/editing bash.
  Read-only subagent bash stays lenient, so a `grep` that finds nothing isn't
  flagged as a failure.
- CLI: hitting the per-turn iteration cap (`-max-iter`) no longer discards the
  turn. It's a soft limit, not a crash — the partial conversation is kept and
  the run can be resumed by typing `continue`, instead of losing all the work.
- Streaming no longer dies on long generations. `http.Client.Timeout` caps the
  entire response lifetime — including the streaming body read — so any single
  model turn that streamed for longer than the 60s client timeout was killed
  mid-stream with "context deadline exceeded ... while reading body", aborting
  the whole turn. `openai.CompatibleStream` now runs with no wall-clock timeout
  and instead uses an idle **stall watchdog** (`streamStallTimeout`, 120s): the
  stream is aborted only when no bytes — token or provider heartbeat — arrive
  for that long, so healthy long/reasoning generations complete. A stall is
  reported distinctly from an ordinary read error.
- Non-streaming requests get a more realistic default timeout (60s → 300s).
  Subagents, the summarizer, and `Extract` use the non-streaming `Call` path,
  where a slow or reasoning model on a large context can legitimately run for
  minutes; 60s was cutting them off. Applies to the OpenAI and OpenRouter
  providers.
- CLI: tool-approval prompts no longer get erased by the activity spinner. The
  spinner's repaint loop shares stderr with the confirmer, so an `approve?`
  prompt was wiped every 80ms — the agent looked hung when it was actually
  waiting on stdin (every edit, and every `bash` in `standard`/`unrestricted`
  mode, hits this). The confirmer now suspends the spinner while it owns the
  terminal and resumes it afterward. EOF/closed stdin declines cleanly instead
  of leaving a dangling prompt line.

### Changed

- CLI: clearer approval prompt with a full key legend `[y/a/A/N]`, and a new
  `A` ("approve all tools this session") option alongside the existing `a`
  ("approve all of this tool"). The startup banner now shows an `approve` row
  so the auto-approve mode (`-yes`) and per-call controls are discoverable.

## v0.2.0 — 2026-06-07

### Added

- AWS Bedrock and Vertex AI Gemini providers. `providers/bedrock` speaks the
  Converse / ConverseStream API with hand-rolled SigV4 signing and AWS
  event-stream decoding; `providers/vertex` speaks Gemini generateContent with
  hand-rolled service-account JWT → OAuth auth. Both are zero-dependency
  (standard library only), support tools and images, and honor
  `GenerationParams` and `Retry-After`.
- Generation controls. `GenerationParams` (temperature, top_p, top_k, stop
  sequences, seed) is now a field on both `luft.Config` and
  `luft.ProviderRequest`, threaded through `Ask`, `AskStream`, `Loop`,
  `LoopStream`, `Agent`, and `Extract`. Fields are pointers/slices so the zero
  value preserves provider defaults (and `temperature: 0` is distinct from
  unset). New `luft.Ptr` helper for setting them. Per-provider support varies
  and unsupported fields are dropped — see the `GenerationParams` doc comment.

### Fixed

- Retries now cover Anthropic's `529` "overloaded" status and the
  `500`/`502`/`503`/`504` server and gateway errors, in addition to `429`.
  Previously only `429` and `503` were retried, so Anthropic overload errors
  failed hard.
- `Retry-After` response headers are now parsed by every provider (new exported
  `luft.ParseRetryAfter`) and honored by the backoff. The retry layer already
  respected `APIError.RetryAfter`, but no provider populated it, so the hint
  was silently ignored until now.

## v0.1.2 — 2026-05-09

### Added

- Image content blocks. New `luft.TypeImage` constant; `ContentBlock`
  gained `Source` (base64 data URI or http(s) URL) and `MediaType` fields.
  Image blocks round-trip as typed fields, not via `Raw`.
- `luft.ImageBlock` helper struct and `luft.NewUserMessageWithImages(text, images)`
  constructor for emitting user-role turns that carry one text block followed
  by image blocks.
- `luft.ToolResult.Images []ImageBlock` for tools that emit image
  attachments. `NewToolResultMessage` flattens images from every tool result
  onto the same canonical user-role message alongside the existing
  `tool_result` blocks; the OpenAI wire serializer splits them into a
  sibling `role:"user"` message at send time.
- `luft.AttachImage(ctx, ImageBlock)` for ToolFuncs to ride image bytes
  back to the model alongside their textual output. The agent loop installs
  a per-call sink and drains it onto `ToolResult.Images`. `WithImageSink`
  exposes the same primitive for unit-testing image-emitting tools without
  standing up a full Loop.
- `tools/workspace/read_file` now recognises images (PNG, JPEG, GIF, WebP,
  BMP, TIFF) by magic-byte sniff with extension fallback. It returns a
  one-line metadata payload (`image: <path> (<mime>, <bytes> B)`) and
  attaches the bytes as a base64 data URI. Bails when the file exceeds
  `MaxFileBytes` rather than emit a corrupt data URI. Text-file behaviour
  is unchanged.
- `tools/web/web_fetch` now recognises `image/*` responses (header first,
  body sniff fallback). Same metadata-text-plus-data-URI shape as
  `read_file`. Bails when the body exceeds `MaxBodyBytes`. HTML-to-text and
  `raw=true` paths are unchanged.

### Changed

- `providers/openai`: the user-role branch of `toOpenAIMessages` now emits
  the OpenAI typed-parts content shape (`[{type:"text",...},{type:"image_url",
  image_url:{url:...}}]`) when any image block is present on the canonical
  message. Plain-string and single-part-text-with-`cache_control` paths
  remain byte-identical for messages without images. The `role:"tool"`
  splitting for `tool_result` blocks is unchanged. Same change applies
  transparently to `providers/openrouter`, which delegates to the shared
  helpers.

## v0.1.1 — 2026-05-08

### Added

- `providers/openrouter` now supports OpenRouter's hosted server-side tools.
  `openrouter.WebSearch(opts)` constructs a `luft.ProviderTool` for the
  `openrouter:web_search` hosted tool; the model decides when to invoke and
  OpenRouter executes the search server-side.
- `openrouter.ProviderTag` constant ("openrouter") for tagging hosted tools;
  the OpenRouter provider now rejects `ProviderTool` entries tagged for
  other providers at request build time.
- Citation surfacing on OpenAI-compatible `Call`: when a backend (e.g.
  OpenRouter web search) attaches `annotations` to the assistant message,
  each entry is emitted as an opaque `luft.ContentBlock` (Type set from
  the annotation's `type`, full JSON in `Raw`). Streaming citations are
  not yet surfaced.

### Changed

- `openai.CompatibleCall` and `openai.CompatibleStream` gained a final
  `allowProviderTools bool` parameter. Stock OpenAI passes `false` (Chat
  Completions does not host tools); OpenRouter passes `true`. External
  callers of these helpers will need to add the new argument.
- `toOpenAITools` now returns `[]json.RawMessage` so opaque hosted-tool
  entries can be spliced alongside function tools.

## v0.1.0 — 2026-05-08

First tagged release. The library and CLI ship together under a single
module version.

### Library

- `Ask` / `AskStream` for one-shot model calls with usage reporting.
- `Loop` / `LoopStream` for tool-using loops over plain `[]Message` history.
- `Extract[T]` for typed structured output, with optional intermediate tools
  and a `Validate` hook (built on `ToolMetadata.Terminal`).
- `Agent` block: a thin composition of client, system prompt, toolset,
  context manager, iteration limit, and hooks. `Step` and `StepStream`.
- `Parallel` for fanning out independent `Ask`/`Loop` calls.
- `Toolset`, `ToolBinding`, `Tools`, `Bind`, `Join`, `MustJoin`. Typed tools
  via `NewTypedTool`. Schema helpers (`Object`, `String`, `Number`,
  `Array`, `Required`, …).
- Middleware: `WithTimeout`, `WithResultLimit`, `WithLogging`,
  `WithPanicRecovery`, `WithConfirmation`.
- `ContextManager` for explicit history trimming with tool-use/result
  integrity preservation; optional summarization.
- Prompt-cache markers (`Ephemeral`, `EphemeralExtended`) honored by
  Anthropic and OpenRouter; transparently dropped by OpenAI providers.
- `Provider` interface plus implementations:
  - `providers/anthropic` — Messages API, server-executed and
    provider-defined tools (web search, code execution, bash, text editor).
  - `providers/openai` — Chat Completions and Responses, with hosted
    tools on Responses (web search, file search, code interpreter,
    image generation).
  - `providers/openrouter` — OpenAI-compatible with cache-marker
    translation for Anthropic backends.
- Sessions: plain `Session` data, `MemoryStore` and `FileStore`
  implementations of the five-method `Store` interface.
- Streaming with `StreamBuffer` for retry-aware partial-output handling.
- Typed errors: `APIError`, `ToolError`, `LoopError`,
  `RetryExhaustedError`, `ErrMissingTool`, `ErrMaxIter`,
  `ErrSessionExists`, `ErrSessionNotFound`.
- Configurable retry with exponential backoff and `OnRetry` callback.
- JSONL session recorder for offline replay and debugging.

### Built-in tools

- `tools/clock` — current UTC time.
- `tools/math` — safe calculator.
- `tools/workspace` — sandboxed `list_directory`, `Glob`, `Grep`,
  `read_file`, `file_info`, and (in the read/write build) exact-string
  `edit_file`.
- `tools/bash` — shell tool with `restricted` / `standard` /
  `unrestricted` safety modes, working directory sandboxing.
- `tools/editor` — provider-trained `str_replace_based_edit_tool`
  (view / create / str_replace / insert).
- `tools/todo` — `todo_write` / `todo_read` for in-conversation
  planning checklists.
- `tools/batch` — fan-out tool that runs 2+ independent read-only
  tool calls concurrently in a single turn.
- `tools/web` — native `web_fetch` with HTML-to-text and pagination.
- `tools/subagent` — wrap any `Agent` as a tool callable by another
  agent; iteration history stays out of the parent's context.

### MCP

- `mcp` package adapts Model Context Protocol servers into ordinary
  toolsets via `mcp.Connect` / `Server.Toolset`.

### CLI (`cmd/luft`)

- Multi-agent CLI coding assistant on OpenRouter:
  - main agent (`x-ai/grok-4.3` by default) with read-only workspace
    tools, bash, editor, todo, batch, and web_fetch.
  - `explore` subagent (`openai/gpt-oss-120b`) for cheap, parallelisable
    repo research and bounded Q&A.
  - `plan` subagent (`x-ai/grok-4.3`) for design, architecture, and
    hard-debugging questions.
- Flags: `-dir`, `-model`, `-explore-model`, `-plan-model`,
  `-no-subagents`, `-no-fetch`, `-bash`, `-yes`, `-max-iter`, `-log`,
  `-version`.
- Env-var fallbacks: `LUFT_MODEL`, `LUFT_EXPLORE_MODEL`,
  `LUFT_PLAN_MODEL`, `LUFT_SUMMARIZE_MODEL`.
- REPL with `:exit`, `:reset`, `:tokens`, `:help`, plus `/compact`
  for summarising history mid-session.
- Unified-diff preview in edit confirmation prompts.
- Optional JSONL session log (`-log auto` writes under
  `~/.config/luft/sessions/`).
- Project memory: `AGENTS.md` and `CLAUDE.md` from the workspace and
  user-level (`~/.config/luft/AGENTS.md`, `~/.claude/CLAUDE.md`) are
  appended to the system prompt.
