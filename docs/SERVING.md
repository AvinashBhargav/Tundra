# Serving Tundra on Ampere

## Choose a launch shape

Start with one local endpoint. A profile records paths and device selection. The command line can override the saved host, port and devices for one launch.

```sh
python configs/prepare.py qwen4 --gpu 0 --host 127.0.0.1 --port 8080
bin/tundra serve --config qwen4.json
```

Check `/health` and `/v1/models`. Send chat to `/v1/chat/completions`. For a LAN deployment, use `--host 0.0.0.0` only after configuring network access controls. The dedicated Glimmer service binds to loopback.

- **A model larger than one card.** On Qwen4, `python configs/prepare.py qwen4 --gpus 2` records a layer split. Use `--gpu 1,3` to select cards explicitly. A runner's native tensor parallel mode divides work inside each layer and has its own model-specific limits.
- **Several independent chats.** Start with `--parallel 2` on a runner with batch slots. Each slot needs its own working memory. Check actual capacity before increasing the count.
- **Multiple copies.** A configuration with `"gpu": [0,1,2,3]` and `"replicas": 2` groups the cards into two independent workers. The router considers available slots, cached prefixes and the estimated time to the first token. For mixed groups on supported engines, `--split mixed` pairs cards in order and leaves an odd card alone.
- **Independent PCIe servers.** On Linux, automatic thread placement separates workers that would otherwise compete for the same CPU core. Explicit CPU placement and restricted affinity masks still apply. Check the service's allowed CPUs before changing `taskset`, container or systemd limits.

In a two-process test, one worker with 8,250 expert slots improved from 145.3 to 263.1 generated tokens/s and from 1,524 to 2,930 prompt tokens/s. Its measured host scheduling wait dropped from 2,743.1 to 1.4 ms per request. These are contention results for simultaneous servers.

With shared KV on Qwen4, the engine reclaims idle cache entries before pausing new admissions at 92% occupancy. Active requests can keep decoding. The default reserves uncached prompt pages and up to 16 tokens of decode growth per request. Add `--admit-strict` to the native engine's `args` in the profile to reserve the full output limit instead. Omitting `max_tokens` in this mode can limit concurrency on long contexts.

## Managed keys and the admin console

Run the following commands as the account that will serve the model. Save each new secret in a password manager when it appears. Only its SHA-256 digest and public ID are kept for authentication.

```sh
bin/tundra keys create --name operator --scope admin
bin/tundra keys create --name notebook --scope inference,read
bin/tundra serve --config qwen4.json --auth --admin-ui --host 127.0.0.1 --port 8080
```

Open [the console](http://127.0.0.1:8080/admin) with the operator key. **Keys** lets you issue, edit, rotate and revoke keys. **Overview** and **Usage** show token counts, outcomes and individual request IDs. **Audit events** lists key changes. Use the notebook key in your client with base URL `http://127.0.0.1:8080/v1`. For example, in a second terminal with the key in `TUNDRA_CLIENT_KEY`, run

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $TUNDRA_CLIENT_KEY" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello"}]}'
```

Choose scopes independently. A key can have several.

| Scope | Access |
| --- | --- |
| `inference` | Generate, list models, tokenize and look up this key's own requests by ID. |
| `read` | Read server metrics and sign in to see this key's usage and exports. |
| `admin` | Manage all keys, inspect usage and audit events, read live request data and change server settings. Add `inference` for generation or server-side MCP tools. |

Send one Bearer credential or one `x-api-key` header. HTTP 401 means the credential was missing, invalid, expired or revoked. HTTP 403 indicates insufficient access. A session cookie works only under `/v1/admin`. Sessions expire after 15 idle minutes or eight hours total. Browser keys stay in memory.

### Configure access

**Creating a key does not enable authentication.** Enable it explicitly with `--auth`, `--auth-dir PATH`, `TUNDRA_AUTH=1`, `TUNDRA_AUTH_DIR` or `auth.enabled`. An ordinary launch ignores the key store. Use foreground `serve` for managed keys. Supervised runtime launches and the dedicated Glimmer SM86 service do not support this mode.

The default directory is `auth` under the account's state directory. Use a dedicated private directory on local storage. The CLI accepts `--dir` or `--auth-dir` and `--config`. The directory flag takes precedence over `TUNDRA_AUTH_DIR` and then the config. Relative config paths resolve beside the config file. To save these options, add an `auth` object to your existing server config and use the same `--config` for key administration.

```json
{
  "auth": {
    "enabled": true,
    "state_dir": "./private-auth",
    "admin_ui": true,
    "admin_remote": false,
    "metering": true,
    "strict_metering": false,
    "image_urls": true
  }
}
```

`--no-admin-ui` hides the console while leaving the authenticated API available. Anyone with a generated image URL can fetch that image. Set `image_urls` to `false` to require inline image responses.

By default, only loopback peers (`127.0.0.0/8`, including IPv4-mapped addresses, and `::1`) can reach the console and admin API. For access from another computer, use `ssh -N -L 8080:127.0.0.1:8080 user@server` and open the same localhost URL. Keep the browser and server ports identical.

**Remote administration uses plain HTTP.** On a trusted LAN, `--auth --admin-ui --admin-remote --host 0.0.0.0` permits remote peers only while an active admin key exists. Startup fails with exit code 2 without one. Network observers can read secrets and sessions. The server checks the exact Host and port, ignores wildcard hosts and forbids cross-origin admin access. Browsers can omit Fetch Metadata on plain LAN HTTP. With `--admin-remote`, the server accepts a missing `Sec-Fetch-Site` header and requires `same-origin` whenever it is present. Browser sign-in, changes and exports require an exact HTTP origin and JSON content type. Session cookies use `SameSite=Strict`, and changes and exports also require the session CSRF token.

For a temporary administrator, inject `TUNDRA_ADMIN_KEY` into the server environment before launch. Use 24 to 512 printable ASCII characters valid in a Bearer token. This key lives in memory and changing it requires a restart. The variable alone does not enable authentication.

To migrate static credentials, run `bin/tundra keys import-config --config qwen4.json` once. Import leaves the source file unchanged. Remove `api_key`, `api_keys` and `telemetry_read_key` from it, clear static credentials from the environment and launch with `--auth`. Static `--api-key` and `--no-api-key` conflict with managed authentication.

### Manage clients

Use the public ID from `keys list` as `KEY_ID`. Rotation revokes the old key and prints a new ID and secret. Rotate to change admin membership. Use `--expires-at` with Unix seconds or `none`. Reservations set aside engine slots for a key, and their sum must fit the service's capacity.

```sh
bin/tundra keys list
bin/tundra keys show "$KEY_ID" --output json
bin/tundra keys update "$KEY_ID" --max-concurrent 1 --reserved-capacity 1
bin/tundra keys rotate "$KEY_ID"
bin/tundra keys revoke "$OTHER_KEY_ID"
```

Local commands work offline. The server checks for changes every half second and stops accepting authenticated traffic if its key data stays stale for 15 seconds. For synchronous changes on a running server, supply `--url` and set `TUNDRA_ADMIN_KEY` in the client environment to an authorized key. The client follows no redirects and never falls back to local files. Use `-q` for just the new secret on creation or rotation, or `--output json` for structured output.

```sh
bin/tundra keys list --url http://127.0.0.1:8080
bin/tundra usage summary --url http://127.0.0.1:8080 --output json
```

### Inspect and maintain usage

```sh
bin/tundra usage summary --interval day
bin/tundra usage requests --key-id "$KEY_ID" --limit 25 --output json
bin/tundra usage requests --request-id "$REQUEST_ID"
bin/tundra usage export --format csv > usage.csv
bin/tundra usage export --format jsonl > usage.jsonl
bin/tundra usage verify
```

Use the response's `X-Request-Id` for a lookup and `--cursor` with `next_cursor` for older records. With `--url`, an inference key can look up its own request by ID. Lists and additional filters require read or admin scope. Filter queries and exports by `--key-id`, `--model`, inclusive `--from` and exclusive `--to` in Unix seconds. Summary filters select UTC bucket starts, hourly by default. The ledger omits prompts and responses. Cached input and reasoning tokens are subsets of input and output respectively. Interrupted prefill can have unknown measured input. Native speed uses completed native measurements with positive decode time.

Metering normally flushes within 250 ms or after 64 events. Last-use timestamps update at most once per minute per key. During a storage stall, inference continues and overflow contributes to aggregate totals only. If the 4,096 overflow buckets fill, check `totals_dropped_db_error` in `/v1/admin/health` and the server warnings. Exports flag missing detail with `incomplete`. Verification checks retained complete hours against raw rows plus folded totals and reports missing intervals. Set `strict_metering` to `true` to reject new requests with HTTP 503 `metering_unavailable` when the writer cannot keep up. Use `--no-metering` to disable usage collection entirely.

Keep `auth.db` and `usage.db` together. Stop the server before copying the private directory, including any WAL files. Automatic retention keeps raw rows for up to 30 days or 1 GiB, hourly totals for 400 days and daily totals indefinitely. Local maintenance commands include `bin/tundra usage prune --days 30 --hourly-days 400` and `bin/tundra usage vacuum` to reclaim disk space. Run vacuum with the server stopped.

## Cache, images and clients

Keep prefix caching on for repeated turns. On engines with a conversation archive, `--kv-archive-gb 4` sets a 4 GiB pinned host-memory budget per engine. Budget separately for host weights and n-gram tables. The archive holds reusable conversation state. Streaming a live context uses a separate `--kv-resident` setting on Qwen4.

The [FROST setup](FROST.md) sets `vision.gpu` to `false` and uses `mmproj-F16.gguf` on the CPU. For supported GPU projectors, `--vision-mode on-demand` keeps the projector in pinned RAM and releases device memory after encoding. Leave space for the temporary GPU peak.

Anthropic streaming clients receive ping events during long waits, tool identifiers use the `toolu_` prefix, and failed tool results retain their error status. For a supported chat template, `--agent-template on` enables the reasoning effort controls and puts changing clock information after the stable prefix.

## LoRA adapters

Add a top-level `lora` array to the JSON file you pass to `--config`. Keep the model's other settings. For example, save this block as `adapters.json` beside the prepared `qwen4.json`.

```json
{
  "lora": [
    {"path": "adapters/domain.lora.gguf", "alias": "work", "scale": 0.75},
    {"path": "adapters/style.gguf", "scale": 0}
  ]
}
```

Place the two GGUF files in `adapters/`. Use `jq` to merge the settings into a new profile, or copy the `lora` field into the profile by hand.

```sh
jq -s 'add' qwen4.json adapters.json > custom.json
bin/tundra serve --config custom.json --plan
bin/tundra serve --config custom.json
```

Tundra loads adapters in array order. Each entry accepts only these fields.

- `path` is required. Relative paths start at the directory containing the **run config**, even when you launch from another directory. Absolute paths and `~/` work too. On Windows, include both the drive and root for a local absolute path, such as `C:/adapters/style.gguf`. Use readable `.gguf` files without semicolons or control characters in the path or colons in the filename.
- `scale` is a finite number that fits a 32-bit float. The default is `1.0`, the trained strength. Zero keeps the adapter in the list with no effect by default. The file must still be valid.
- `alias` is an optional, case-sensitive name for requests. Start with an ASCII letter or underscore, then use letters, digits, underscores or hyphens. Use distinct adapter names and aliases. The default name is the filename without the `.gguf` and optional `.lora` suffixes. A numeric name cannot be another adapter's zero-based index.

One source sets the entire list. Repeated `--lora` flags take priority over `TUNDRA_LORA`, then the legacy `STRATA_LORA`, then the JSON array. A higher-priority list replaces the saved adapters and their aliases for that launch. An empty array clears saved adapter arguments. These commands each load just the domain adapter.

```sh
bin/tundra serve --config custom.json --lora adapters/domain.lora.gguf:0.5
TUNDRA_LORA='adapters/domain.lora.gguf:0.5' bin/tundra serve --config custom.json
```

Use `;` between environment entries. An empty variable is unset. A list of separators alone is invalid. CLI and environment paths start at the launch directory. The plan checks paths and runner support for the selected list. The native loader checks adapter architecture, tensor sizes and expert layout when it loads the model.

Start with one GPU. Qwen4 and Flash-Next support dense and routed-expert adapters. Qwen4 FROST packs accept only dense and shared-expert adapters. Routed experts require standard GGUF/IQ layouts. Hy4.1-Flash and Muse-Glimmer accept compatible dense projections. Mistral 5 Nano and DeepSeek V4.1 support adapters on their native runners. Inkling does not accept LoRA.

If the worker advertises `lora_dynamic_scales=1`, a request can set strengths for one generation. For the JSON example, `"lora_scales": {"work": 0.5}`, `"lora_scales": {"0": 0.5}` and `"lora_scales": [0.5, 0]` have the same effect. Objects accept aliases, filenames, paths, default names and zero-based indices. Omitted entries keep their startup strengths. Lists need one finite number per adapter in load order. All replicas must agree on adapter order and defaults.

## Docker and upgrades

From a source checkout on Linux, install Docker Compose and NVIDIA Container Toolkit. Place weights under `packaging/docker/models/<profile>/`. Make `models/` and `config/` writable by container UID 10001. The image build downloads the matching published Linux release.

```sh
cd packaging/docker
docker compose build
docker compose run --rm tundra-prepare
docker compose up -d
```

Set `TUNDRA_PROFILE` to choose a model. Set `TUNDRA_GEOMETRY=flash_next` for Flash-Next. A CPU-only archive smoke test checks extraction, libraries and launcher startup without loading a model. Real inference requires GPU access.

For an extracted installation, use `bin/tundra update --check` before updating. Stable is the default channel. The rolling nightly builds both Linux variants and checks each archive in Docker. See the [channel and rollback guide](UPDATING.md). For containers, rebuild with the desired image version.
