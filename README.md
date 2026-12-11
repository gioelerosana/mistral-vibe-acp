<img src="assets/icon.svg" width="64" height="64" alt="">

# mistral-vibe-acp

A [Hermes Agent](https://github.com/NousResearch/hermes-agent) model-provider plugin that uses
[Mistral Vibe](https://github.com/mistralai/mistral-vibe) as the model behind Hermes. It talks to
the stock `vibe-acp` binary over the [Agent Client Protocol](https://agentclientprotocol.com), so
your Vibe login pays for the model calls and Hermes runs the agent loop and tools.

Hermes stays in charge. Vibe only produces the model's text. Its own tools are switched off, and the
tool calls go back to Hermes, which runs them with its usual approvals.

Nothing in Vibe is patched and there is no platform-specific code. Tested on Linux with Vibe 3.1.5 and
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
session opens (no inference). The thinking level is the one set for the model in your Vibe config.

## How it works

- **Stock `vibe-acp`, set up from outside.** The plugin starts `vibe-acp` with `VIBE_*` environment
  overrides, which Vibe reads as a config layer. Your `~/.vibe/config.toml` is never written. These
  overrides select a bundled agent profile (`vibe_bridge/agents/hermes-acp-backend.toml`). That
  profile uses Vibe's minimal prompt, matches no tool, and tells the model to use Hermes's tools. MCP, skills,
  subagents, project context, session logging, title generation and auto-update are turned off
  for these processes.
- **Tool bridge.** Each Hermes request is rendered as one prompt: system instructions, the tool
  list, and the conversation, including earlier tool calls and their results. The model answers
  with fenced ` ```hermes ` blocks holding `{"name": …, "arguments": {…}}`. These are parsed back into
  OpenAI `tool_calls`, and the markup is never shown in streamed text. A block that was cut off makes
  the plugin ask the model once more instead of handing Hermes a reply that lost its call. Images in
  user messages are sent as ACP image blocks.
  The fence is deliberate: served models turn tag-shaped calls (`<tool_call>`, `<hermes_call>`) into
  native function calls, which Vibe refuses without reporting them, so each one wastes a model request.
- **Vibe's own tools never run; their calls go to Hermes.** Vibe always declares its `read_file`,
  `write_file`, `edit` and `bash` functions to the model, and models often prefer them. Every Vibe
  tool is denied by policy before it runs. When the model calls one of these four, the plugin
  maps the call onto the Hermes tool that does the same thing (`read_file`, `write_file`, `patch`,
  `terminal`), stops the Vibe turn, and returns the call to Hermes. Calls with no Hermes equivalent
  are refused; a model that keeps trying is stopped after 3 attempts with a clear error. A permission
  request that gets through anyway is answered "reject".
- **Warm processes, fresh sessions.** A `vibe-acp` process takes about 2.5 s to start, so processes
  are kept warm and reused. Concurrent requests share a process. Each request gets its own ACP session, which is closed
  afterwards.
- **One process per model.** In Vibe 3.x, the ACP `session/set_config_option` call (used to switch
  model or thinking level) saves the choice as your default in `~/.vibe/config.toml`. To avoid
  that, the model is chosen with `VIBE_ACTIVE_MODEL` when the process starts, and the plugin
  checks that the session really uses the requested model. Vibe would otherwise quietly fall back
  to the default. An unknown model gives a 404 that lists the models on offer.
- **Errors map to HTTP-style codes** so Hermes's retry and fallback logic works: 401 when Vibe is
  logged out, 429 when rate limited, 404 ("model not found", so Hermes falls back instead of retrying)
  for an unknown model, 503 when the process died, 502 otherwise.
  Cancelling a turn in Hermes sends `session/cancel`. A timeout throws away the stuck process.

## Environment

| Variable | Default | Meaning |
| --- | --- | --- |
| `HERMES_VIBE_ACP_COMMAND` | `vibe-acp` on `PATH`, then the uv tool directory | Command to start |
| `HERMES_VIBE_ACP_ARGS` | – | Extra arguments (shell-split) |
| `HERMES_VIBE_IDLE_SECONDS` | `600` | Stop a warm process after this long unused |
| `HERMES_VIBE_MAX_PROCESSES` | `3` | Warm processes kept (one per model in use) |
| `HERMES_VIBE_WARM` | `1` | `0` starts a process per request |
| `HERMES_VIBE_PASS_ENV` | – | Extra variable names (comma-separated) to pass to Vibe |
| `HERMES_VIBE_KEEP_MISTRAL_API_KEY` | `0` | `1` passes `MISTRAL_API_KEY` to Vibe |

`vibe-acp` gets only a short allowlist of the Hermes environment: `PATH`, `HOME`, locale,
proxy and CA variables, `VIBE_*`, `MISTRAL_*`, and the API-key variables named by your Vibe
providers. Hermes's own secrets are not passed. `MISTRAL_API_KEY` is dropped unless you opt in, so
Vibe uses its own login and does not bill a different key without you noticing.

## Limits

- Vibe always adds its base system prompt and its tool declarations (about 4.7k tokens together) to
  every request. Mistral's prompt cache usually covers most of a request (90–99% in testing).
- Every Hermes request is a fresh Vibe session holding the whole conversation, so each request
  carries the full history (cached, as above).
- If Mistral's API stalls, Vibe waits up to 5 minutes before it retries; the plugin does not cut
  that short, because long native tool calls also produce no output while they are written.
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

- `tests/test_e2e_vibe.py` – the real `vibe-acp` against a fake LLM
- `tests/test_failures.py` – crashes, hangs, old versions and permission requests, using a fake ACP agent
- `tests/test_transcript.py` – prompt rendering and tool-call parsing, with fuzzing
- `tests/test_config.py` – environment allowlist and agent profile
- `tests/test_native.py` – mapping of Vibe tool calls onto Hermes tools

The plugin logs one `Vibe turn:` line per request (`hermes.mistral_vibe_acp` logger) with the model
requests Vibe made (`steps`; 2 or fewer is normal), calls handed to Hermes, and token counts.
