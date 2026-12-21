<img src="assets/icon.svg" width="64" height="64" alt="">

# mistral-vibe-acp

A [Hermes Agent](https://github.com/NousResearch/hermes-agent) model-provider plugin that uses
[Mistral Vibe](https://github.com/mistralai/mistral-vibe) as the model behind Hermes. It talks to
the stock `vibe-acp` binary over the [Agent Client Protocol](https://agentclientprotocol.com), so
your Vibe login pays for the model calls and Hermes runs the agent loop and tools.

Hermes stays in charge. Vibe only produces the model's text. Its own tools are switched off, and the
tool calls go back to Hermes, which runs them with its usual approvals.

The plugin runs the stock Vibe binary. Tested on Linux with Vibe 3.1.5 and
Hermes 0.23, with Mistral Large 4, GLM 5.3, GLM 5.3 Flash and DeepSeek V4.1 Flash, on real multi-step
coding tasks.

## Requirements

- Hermes Agent ≥ 0.23.4
- Mistral Vibe ≥ 3.0 with `vibe-acp` on `PATH` (`uv tool install mistral-vibe`)
- A working Vibe login: run `vibe --setup` once, then check with `vibe -p "hi"`

## Install

```sh
hermes plugins install gioelerosana/mistral-vibe-acp --enable
```

Or copy this directory to `$HERMES_HOME/plugins/mistral-vibe-acp/` (default `~/.hermes/plugins/`).

### Hermes in Docker

`vibe-acp` has to run inside the Hermes container, next to the gateway. In the official
`nousresearch/hermes-agent` image Hermes runs as `hermes` (uid 10000). Its home and `HERMES_HOME`
are `/opt/data`, the volume that survives the container being recreated. `/opt/data/.local/bin` is
already on `PATH`. So install Vibe and its login into that volume, as that user:

```sh
# 1. uv and Vibe, into /opt/data/.local (vibe-acp lands in /opt/data/.local/bin, already on PATH)
docker exec -u 10000 hermes sh -c 'curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh'
docker exec -u 10000 hermes /opt/data/.local/bin/uv tool install mistral-vibe

# 2. The Vibe login, in /opt/data/.vibe: either sign in inside the container ...
docker exec -it -u 10000 hermes vibe --setup
# ... or copy your existing login (only .env and config.toml, readable by uid 10000 alone)
docker exec -u 10000 hermes mkdir -p /opt/data/.vibe
docker cp ~/.vibe/.env hermes:/opt/data/.vibe/.env
docker cp ~/.vibe/config.toml hermes:/opt/data/.vibe/config.toml
docker exec hermes sh -c 'chown -R 10000:10000 /opt/data/.vibe && chmod 700 /opt/data/.vibe && chmod 600 /opt/data/.vibe/.env'

# 3. Check, then install the plugin and restart the gateway
docker exec -u 10000 hermes vibe -p "hi"
docker exec -u 10000 hermes hermes plugins install gioelerosana/mistral-vibe-acp --enable
docker restart hermes
```

Notes:

- Do not bind-mount the host's Vibe install. A uv tool environment points at a Python interpreter
  under the host user's home, which the container doesn't have. Mounting `~/.vibe` read-only doesn't
  work either, because Vibe writes its logs there. A copied login is independent of the host's: run
  `vibe --setup` again in both places if you change it.
- Upgrade Vibe with `docker exec -u 10000 hermes /opt/data/.local/bin/uv tool upgrade mistral-vibe`.
  The warm processes pick up the new version on their own (see [Updates and restarts](#updates-and-restarts)).
- If your stack injects a `MISTRAL_API_KEY` into Hermes, the plugin keeps it away from Vibe, so Vibe
  still bills your Vibe login. Set `HERMES_VIBE_KEEP_MISTRAL_API_KEY=1` to have Vibe use that key
  instead.
- If `vibe-acp` is elsewhere, set `HERMES_VIBE_ACP_COMMAND` to its absolute path. If the login is
  elsewhere, set `VIBE_HOME`. Set these and the other `HERMES_VIBE_*` variables in the container's
  environment (the `environment:` block in compose).
- Each warm process uses about 270 MB. Lower `HERMES_VIBE_MAX_PROCESSES` if the container has a
  tight memory limit.

## Use

```sh
hermes --provider mistral-vibe-acp -m mistral-large-4
```

or in `config.yaml`:

```yaml
model:
  provider: mistral-vibe-acp
  default: mistral-large-4
```

The model list comes from your own Vibe setup. You can use a model's alias as Vibe defines it. Leave
the model empty, or set it to `mistral-vibe-acp`, to use Vibe's default model. The plugin itself
resolves the shortcuts `large`, `glm`, `glm-flash` and `deepseek`.

The context window Hermes plans for is the one Vibe enforces for that model, read from Vibe when the
session opens (no inference).

### Thinking level

Hermes's reasoning effort (`/reasoning`, `agent.reasoning_effort` in `config.yaml`, or the setup
picker) picks the model's thinking level for each request. Without one, the model runs at the level
set for it in your Vibe config. Each model accepts its own levels, read from Vibe. A request for a
level the model lacks gets the nearest weaker one:

| Hermes | Vibe level (first that the model has) |
| --- | --- |
| `none` | `off`, then the model's weakest level |
| `minimal` | `minimal`, `off`, … |
| `low` / `medium` / `high` | the same, else the next weaker one |
| `xhigh` | `xhigh`, `high`, … |
| `max` / `ultra` | `max`, `xhigh`, `high`, … |

For example, `zai-glm-5-3` has `low`, `high` and `max`, so `medium` runs as `low`. When Mistral's API
rejects a level the Vibe config lists (Mistral Large 4 refuses `off`), the plugin logs it once,
retries at the model's default, and stops asking for that level.

The level is never set through ACP, which would save it in `~/.vibe/config.toml`. It reaches Vibe
as a `VIBE_MODELS` override, so each model and level pair runs in its own warm process.

## How it works

- **Stock `vibe-acp`, set up from outside.** The plugin starts `vibe-acp` with `VIBE_*` environment
  overrides, which Vibe reads as a config layer. Your `~/.vibe/config.toml` is never written. These
  overrides select a bundled agent profile (`vibe_bridge/agents/hermes-acp-backend.toml`), which is
  also embedded in memory so a temp-directory cleanup of Hermes' frozen plugin copy cannot disable
  tool isolation. That profile uses Vibe's minimal prompt, matches no tool, and tells the model to
  use Hermes's tools. MCP, skills, Vibe plugins, subagents, auto-approve/permission-bypass flags,
  filesystem watchers, project context, session logging, title generation, telemetry (by default),
  and auto-update are turned off for these processes.
- **Tool bridge.** Each Hermes request is rendered as one prompt: system instructions, the tool
  list, and the conversation, including earlier tool calls and their results. The model answers
  with fenced ` ```hermes ` blocks holding `{"name": …, "arguments": {…}}`. These are parsed back into
  OpenAI `tool_calls`. The bridge enforces `tool_choice` for both text and native calls. Only tools
  offered for this turn can reach Hermes. If a block is invalid or a required call is missing, the
  bridge retries once and counts both attempts in usage. A second invalid batch raises an error.
  Inline images in user messages are sent as ACP image blocks.
  The fence is deliberate: served models turn tag-shaped calls (`<tool_call>`, `<hermes_call>`) into
  native function calls, which Vibe refuses without reporting them, so each one wastes a model request.
- **Vibe's own tools never run; their calls go to Hermes.** Vibe always declares its `read_file`,
  `write_file`, `edit` and `bash` functions to the model, and models often prefer them. Every Vibe
  tool is denied by policy before it runs. When the model calls one of these four, the plugin
  maps the call onto the Hermes tool that does the same thing (`read_file`, `write_file`, `patch`,
  `terminal`), stops the Vibe turn, and returns the call to Hermes. Calls with no Hermes equivalent
  are refused. Repeated refusals stop the turn with an error. A permission
  request that gets through anyway is answered "reject".
- **Warm processes, fresh sessions.** A `vibe-acp` process takes about 2.5 s to start, so processes
  are kept warm and reused. Concurrent requests share a process. Each request gets its own ACP session.
  The next session is opened ahead of time and closed in the background, which takes about 0.3 s off
  each request. Hermes asks for the context length when an agent starts, and the plugin uses that
  moment to warm the model's process.
- **One model request per Vibe turn.** Each session is limited to one model request (`max_turns`,
  a session setting that Vibe does not save). Vibe used to spend a second, full-price request
  reacting to its own refusal of a native tool call. A native call that Hermes can't run is refused,
  and the model is asked once more, with a note that names Hermes's tools.
- **One process per model.** In Vibe 3.x, the ACP `session/set_config_option` call (used to switch
  model or thinking level) saves the choice as your default in `~/.vibe/config.toml`. To avoid
  that, the model is chosen with `VIBE_ACTIVE_MODEL` when the process starts, and the plugin
  checks that the session really uses the requested model. Vibe would otherwise quietly fall back
  to the default. An unknown model gives a 404 that lists the models on offer.
- **Errors map to HTTP-style codes** so Hermes's retry and fallback logic works: 401 when Vibe is
  logged out, 429 when rate limited, 404 ("model not found", so Hermes falls back instead of retrying)
  for an unknown model, 503 when the process died, 502 otherwise.
  Cancelling a turn in Hermes (Ctrl-C, `/stop`, a gateway interrupt) sends `session/cancel`. A
  timeout retires the stuck process. Other active sessions can finish before it closes.
- **Stall watchdog.** If the model sends no output (text, thinking or tool calls) for
  `HERMES_VIBE_STALL_SECONDS` (default 120), the plugin cancels the turn and raises a timeout. Hermes
  retries it on a fresh session. Vibe's own bookkeeping updates do not count as output. The plugin
  also sets Vibe's `api_timeout` and `api_stream_idle_timeout` to 60 s past that limit, unless you
  set `VIBE_API_TIMEOUT` or `VIBE_API_STREAM_IDLE_TIMEOUT` yourself. Without the watchdog, a hung
  call lasted until Hermes gave up (about 10 minutes). `0` turns the watchdog off. A native tool call
  shows no output while the model writes it, so a call that takes longer than the limit to write is
  cut off and retried. Raise the limit if that happens.

## Updates and restarts

| What changed | What to do |
| --- | --- |
| Vibe (`uv tool upgrade mistral-vibe`) | Nothing |
| Vibe login (`~/.vibe/.env`) or `~/.vibe/config.toml` | Nothing |
| This plugin's code | Restart Hermes and its gateway (`hermes gateway restart`, or restart the container) |

Each warm process remembers the Vibe binary, package, login and config it started with. When one of
them changes on disk, the next request starts a new process. A turn still running on the old process
finishes first, then that process stops. Python cannot reload a plugin in place, so changes to this
plugin need a restart. The plugin logs a warning once when it sees that its files changed.

No process outlives Hermes. On exit the plugin stops its processes. If Hermes is killed, even by
SIGKILL, `vibe-acp` sees its stdin close and exits. On Linux it also gets a parent-death signal,
which covers a `vibe-acp` stuck on a hung API call.

## Environment

| Variable | Default | Meaning |
| --- | --- | --- |
| `HERMES_VIBE_ACP_COMMAND` | `vibe-acp` on `PATH`, then the uv tool directory | Command to start |
| `HERMES_VIBE_ACP_ARGS` | – | Extra arguments (shell-split) |
| `HERMES_VIBE_IDLE_SECONDS` | `1800` | Stop a warm process after this long unused |
| `HERMES_VIBE_MAX_PROCESSES` | `4` | Warm processes kept (one per model and thinking level in use; about 270 MB each) |
| `HERMES_VIBE_MAX_CONCURRENT` | `4` | Max concurrent model turns per Hermes process (`0`: unlimited; queued turns wait fairly within timeout) |
| `HERMES_VIBE_STALL_SECONDS` | `120` | Cancel and retry a turn after this long with no model output (`0`: off) |
| `HERMES_VIBE_WARM` | `1` | `0` starts a process per request |
| `HERMES_VIBE_TELEMETRY` | `0` | `1` allows Vibe telemetry (off by default unless `VIBE_ENABLE_TELEMETRY` is exported) |
| `HERMES_VIBE_PASS_ENV` | – | Extra variable names (comma-separated) to pass to Vibe |
| `HERMES_VIBE_KEEP_MISTRAL_API_KEY` | `0` | `1` passes `MISTRAL_API_KEY` to Vibe |

These knobs can also be set under `plugins.entries.mistral-vibe-acp.settings` in Hermes' `config.yaml` (environment variables take precedence).

`vibe-acp` gets only a short allowlist of the Hermes environment: `PATH`, `HOME`, locale,
proxy and CA variables, `VIBE_*`, `MISTRAL_*`, and the API-key variables named by your Vibe
providers. Hermes's own secrets and secret-source vault bootstrap tokens (such as
`OP_SERVICE_ACCOUNT_TOKEN` and `BWS_ACCESS_TOKEN`) are always stripped, even if listed in
`VIBE_PROVIDERS` or `HERMES_VIBE_PASS_ENV`. `MISTRAL_API_KEY` is dropped unless you opt in, so
Vibe uses its own login and does not bill a different key without you noticing.

## Limits

- Vibe always adds its base system prompt and its tool declarations (about 4.7k tokens together) to
  every request. Mistral's prompt cache usually covers most of a request (90–99% in testing).
- Every Hermes request is a fresh Vibe session holding the whole conversation, so each request
  carries the full history (cached, as above).
- A stalled model request costs up to `HERMES_VIBE_STALL_SECONDS` before Hermes retries it.
- Vibe declares its own tools to the model anyway (they can't be removed), so a model sometimes
  calls them. Translated calls take one model request. A refused call can trigger one retry.
- Usage counts in the usage limits of your Mistral plan, as Vibe would. Vibe's telemetry settings
  are left as you configured them.
- Tool calls go through text, so a weak model can sometimes produce a malformed call. Malformed
  blocks are dropped rather than run.

## Development

The tests need `vibe-acp` installed. They never touch your Vibe config or account: each one runs
Vibe with its own `VIBE_HOME` against a scripted local OpenAI-compatible server.

```sh
python -m pytest tests
```

- `tests/test_hermes.py` – plugin discovery and a tool round trip when Hermes is installed
- `tests/test_policy.py` – tool selection, invalid batches and retry usage
- `tests/test_e2e_vibe.py` – the real `vibe-acp` against a fake LLM
- `tests/test_failures.py` – crashes, hangs, old versions and permission requests, using a fake ACP agent
- `tests/test_transcript.py` – prompt rendering and tool-call parsing, with fuzzing
- `tests/test_config.py` – environment allowlist and agent profile
- `tests/test_native.py` – mapping of Vibe tool calls onto Hermes tools
- `tests/test_thinking.py` – reasoning effort to thinking level, per request
- `tests/test_lifecycle.py` – stall watchdog, recycling after updates, no orphan processes, pre-warming

The plugin logs one `Vibe turn:` line per request (`hermes.mistral_vibe_acp` logger). The line gives
the model, the thinking level and Vibe's step count (`steps`; 2 or fewer is normal). It also gives
the calls handed to Hermes and the refused calls, tokens in, out and cached, and the time to open the
session, to the first output and in total.
