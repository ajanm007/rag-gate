# rag-gate

Cuts low-confidence LLM streams and suppresses still-buffered frames, using the logprobs the model already computes during generation — no extra LLM call, no judge model, no retrieval-score threshold. Sub-ms added latency (p50 ~0.2–0.4ms), measured at 200 concurrent streams within ~5% of direct throughput.

The signal works on short-answer QA: mean token logprob ranks correct vs. incorrect answers with **AUROC 0.73–0.85** (measured, n=100, two model families — see `benchmarks/signal_decision.md`). It's not calibrated probability — a logprob is the model's conditional likelihood for one token, not P(answer is correct) — which is exactly why the threshold has to be calibrated on labeled data (`/v1/rag-gate/calibrate` below) rather than trusted as-is. It's also temperature-dependent (see Known limitations) — calibrate at the temperature you serve at. **The signal strength above does not generalize to every answer shape** — it's weaker on long reasoning traces and not yet confirmed at all on open-ended prose answers (see Known limitations).

It is not a model, and not a RAG framework. It's a wire-level proxy with one job: decide if the model is confident enough to trust.

## Try it in 30 seconds (no API key)

```bash
docker compose up
curl -N -X POST localhost:8080/v1/chat/completions \
  -H 'content-type: application/json' -H 'x-mock-profile: low' -d '{}'
```

The stream is cut mid-generation and ends with a decision frame:

```json
{"rag_gate_decision": "ABSTAIN", "confidence_score": -2.75, "tokens_evaluated": 4, "threshold_used": -1.2}
```

(`x-mock-profile: high` instead runs the mock at high confidence and gets a normal full ANSWER passthrough — same command, no key, no network dependency.)

## Status

Pre-1.0, but functionally verified. The core proxy, confidence evaluator, calibration endpoint, and stream chunk reassembly (see Known limitations) are implemented and tested including live end-to-end verification against a mock upstream and real OpenAI-compatible endpoints (historically xAI's Grok API; currently live-verified end-to-end — gating included — against `openai/gpt-4o-mini` via OpenRouter, with a decision frame firing on real logprobs). An Ollama `/api/chat` transport (NDJSON) is implemented and tested end-to-end against a mock Ollama upstream — but see Known limitations for why confidence gating is inert against Ollama today. Published on crates.io as `rag-gate`. Three upstream transports: OpenAI-compatible SSE, Ollama NDJSON, and Gemini native SSE (gating expected live on Vertex AI per Google's docs — synthetic-tested, live verification pending; forward-compatible on AI Studio).

## Quick start against a real upstream

Install the binary from crates.io:

```bash
cargo install rag-gate
RAGGATE_UPSTREAM_URL=https://api.openai.com rag-gate
```

Or build from source:

```bash
cargo build --release
RAGGATE_UPSTREAM_URL=https://api.openai.com ./target/release/rag-gate
```

Point your client at `rag-gate` instead of the upstream directly:

```bash
curl -N -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "..."}]}'
```

`rag-gate` forwards the request upstream (auto-injecting `stream: true` and `logprobs: true`), streams the response back token by token, and — if confidence drops below threshold mid-stream — cuts the stream short, discards frames still in its lookahead buffer, and emits a decision frame (frames already delivered cannot be recalled):

```json
{"rag_gate_decision": "ABSTAIN", "confidence_score": -1.47, "tokens_evaluated": 23, "threshold_used": -1.2}
```

## How it works

```mermaid
flowchart TD
    A([Client Request]) --> B[rag-gate]
    B --> C[Inject stream=true\nlogprobs=true]
    C --> D[Forward to upstream\nLLM API]
    D --> E[SSE / NDJSON stream\nwith per-token logprobs]
    E --> F{Token count\n>= min_tokens?}
    F -- No / Warmup --> G[Buffer token\nPass through]
    G --> E
    F -- Yes --> H{Mean logprob\nconfidence?}
    H -- "conf >= alpha\n(e.g. ≥ -0.5)" --> I[✅ ANSWER\nStream continues normally]
    H -- "beta <= conf < alpha\n(e.g. -1.2 to -0.5)" --> J[⚠️ ESCALATE\nCut stream\nEmit decision frame]
    H -- "conf < beta\n(e.g. < -1.2)" --> K[❌ ABSTAIN\nCut stream\nEmit decision frame]
    I --> L([Client receives\nfull response])
    J --> M([Client receives\ndecision frame\n+ handles retry])
    K --> N([Client receives\ndecision frame\n+ suppresses answer])

    style I fill:#1a7a1a,color:#fff
    style J fill:#b37400,color:#fff
    style K fill:#8b1a1a,color:#fff
    style A fill:#1a3a6b,color:#fff
    style L fill:#1a3a6b,color:#fff
    style M fill:#1a3a6b,color:#fff
    style N fill:#1a3a6b,color:#fff
```

Confidence is the mean token logprob over the generated sequence so far:

```
confidence(tokens) = (1 / N) * Σ logprob(token_i)
```

```
confidence >= alpha        -> ANSWER    (stream continues normally)
beta <= confidence < alpha -> ESCALATE  (cut stream, emit decision frame)
confidence < beta          -> ABSTAIN   (cut stream, emit decision frame)
```

Evaluation happens incrementally per stream chunk, with a small lookahead buffer so tokens aren't forwarded before the first confidence check has a chance to fire.

A **warmup floor** (`min_tokens`, default 4) suppresses any ABSTAIN/ESCALATE until at least that many tokens have been evaluated: the mean over one or two tokens is too noisy to act on — a single low-probability opening token ("Well", "Hmm") shouldn't cut an answer that would have recovered. Set `min_tokens = 1` to disable.

Default thresholds: `alpha = -0.5`, `beta = -1.2`, `min_tokens = 4`.

## Configuration

Via `rag-gate.toml` in the working directory, or environment variables (env vars win):

```toml
[proxy]
listen_addr = "0.0.0.0:8080"
upstream_url = "https://api.openai.com"

inject_logprobs = true
max_body_bytes = 2097152
connect_timeout_secs = 10

[thresholds]
answer_alpha = -0.5
abstain_beta = -1.2
min_tokens = 4
degenerate_guard = true
```

| Env var | Overrides |
| --- | --- |
| `RAGGATE_CONFIG` | Path to the TOML config file (default: `rag-gate.toml`) |
| `RAGGATE_LISTEN_ADDR` | `proxy.listen_addr` |
| `RAGGATE_UPSTREAM_URL` | `proxy.upstream_url` |
| `RAGGATE_ANSWER_ALPHA` | `thresholds.answer_alpha` |
| `RAGGATE_ABSTAIN_BETA` | `thresholds.abstain_beta` |
| `RAGGATE_MIN_TOKENS` | `thresholds.min_tokens` |
| `RAGGATE_DEGENERATE_GUARD` | `thresholds.degenerate_guard` — detect the temperature-0/greedy logprob artifact (running mean ≈ 0 past 16 tokens), warn + disable gating for that stream (default `true`) |
| `RAGGATE_INJECT_LOGPROBS` | `inject_logprobs` — set `false` for upstreams that reject the logprobs field (e.g. Gemini's OpenAI-compat layer, or Gemini AI Studio's native endpoint where no model has logprobs enabled) |
| `RAGGATE_MAX_BODY_BYTES` | `max_body_bytes` — client request body cap (default 2 MiB) |
| `RAGGATE_CONNECT_TIMEOUT_SECS` | `connect_timeout_secs` — upstream connect timeout (default 10s) |

All incoming request headers except hop-by-hop headers (`Connection`, `Transfer-Encoding`, `Host`, etc.) are forwarded to the upstream as-is — so provider-specific auth headers like Azure's `api-key`, Anthropic-compat's `x-api-key`, and `OpenAI-Organization` pass through, not just `Authorization`. `rag-gate` never stores or logs API keys.

## Calibration

`POST /v1/rag-gate/calibrate` takes labeled samples (mean logprobs + correctness) and a target coverage, and returns threshold values that satisfy that coverage at (approximately) minimum risk, computed from an actual risk-coverage sweep with trapezoidal AURC integration:

```bash
curl -X POST http://127.0.0.1:8080/v1/rag-gate/calibrate \
  -H "Content-Type: application/json" \
  -d '{
    "target_coverage": 0.8,
    "samples": [
      {"correct": true, "logprobs": [-0.1, -0.2, -0.1]},
      {"correct": false, "logprobs": [-1.5, -2.2, -1.8]}
    ]
  }'
```

```json
{
  "optimal_alpha": -0.48,
  "optimal_beta": -1.15,
  "aurc_at_target_coverage": 0.143,
  "abstain_rate": 0.18,
  "escalation_rate": 0.06
}
```

See `test_calibrate.py` for a runnable example.

### Offline evaluation: `rag-gate evaluate`

The same threshold-search and risk-coverage math backing `/calibrate` is also available as a CLI report against a saved dataset — useful for scoring an eval run (like the ones in `benchmarks/`) without standing up the proxy:

```bash
rag-gate evaluate --dataset benchmarks/gsm8k_pilot_results_n100.json --target-coverage 0.8
```

```text
rag-gate evaluate: benchmarks/gsm8k_pilot_results_n100.json
target coverage: 0.80
+--------------------+----------+
| n                  |      100 |
| n_correct          |       93 |
| accuracy           |   0.9300 |
| optimal_alpha      |  -0.1794 |
| optimal_beta       |  -0.3123 |
| coverage           |   0.8000 |
| risk               |   0.0375 |
| aurc               |   0.0246 |
| false_accept_rate  |   0.0375 |
| false_abstain_rate |   0.0000 |
| abstain_rate       |   0.0000 |
| escalation_rate    |   0.2000 |
+--------------------+----------+
answered 80/100  abstained 0/100  escalated 20/100
```

Add `--json` for machine-readable output instead of the table. The dataset file must be either `{"results": [...]}` or a bare `[...]` array of records, each with at least `confidence` (f64) and `correct` (bool) — every other field (question text, gold answers, raw logprobs, model metadata) is read and ignored. `rag-gate` with no subcommand (or `rag-gate serve`) still starts the proxy as before; `evaluate` never binds a port.

### Validate the signal on your own data: `benchmarks/live_eval.py`

`rag-gate evaluate` only scores a dataset that's already been run — it can't tell you whether the confidence signal holds for *your* model and *your* questions. `live_eval.py` closes that loop: it takes a plain `{question, gold_answer}` dataset, actually calls a real OpenAI-compatible upstream for each question (streaming, with logprobs), scores the answer, and hands the result straight to `rag-gate evaluate` for the report — so you get the same table above, but for your own workload instead of `benchmarks/`'s.

```bash
python benchmarks/live_eval.py \
  --dataset questions.json \
  --upstream https://openrouter.ai/api \
  --model openai/gpt-4o-mini \
  --output results.json \
  --rag-gate-bin target/release/rag-gate
```

`questions.json` is a bare array: `[{"question": "...", "gold_answer": "..."}, ...]`. The API key is read from `--api-key`, or the env var named by `--key-env` (default `OPEN_ROUTER_KEY`), or `src/.env` as a fallback — same convention as the `benchmarks/*.py` scripts.

**Correctness is exact match only** (trim + lowercase, nothing fuzzier) — deliberately, so the verdict is never arguable. That means it will call a genuinely correct answer wrong if it doesn't match the gold string exactly (e.g. a model answering `"Eight."` against a gold value of `"8"`) — the per-question line printed to stderr always shows the model's raw answer next to the verdict, so a false negative like that is visible immediately rather than hidden inside an aggregate number. This script never re-implements any of `rag-gate evaluate`'s scoring math itself; it only produces `{confidence, correct}` records and calls the real binary as a subprocess for the report, so the two can't silently disagree.

## Performance

Measured added latency (rag-gate vs. calling the upstream directly), release build, local loopback against a 20-token streamed response, 200 requests:

| Percentile | Added overhead |
| --- | --- |
| p50 | \~0.2–0.4ms |
| p99 | \~3.6–4.0ms |

Both comfortably under the &lt;5ms p99 target. This measures rag-gate's own processing cost (SSE parsing, confidence evaluation, buffering) in isolation; real-world overhead will also include whatever network hop is introduced by routing through the proxy, which depends entirely on your deployment topology (same-host vs. remote).

### Concurrent-stream throughput

`examples/throughput_bench.rs` measures the release binary under many simultaneous streams: a mock SSE upstream (15ms inter-token delay, 20 tokens/stream) runs in-process, the actual `target/release/rag-gate` runs as a subprocess, and each concurrency level takes the best of three interleaved direct-vs-proxied runs:

```bash
cargo build --release && cargo run --release --example throughput_bench
```

| Concurrent streams | Added p50 / p99 (ms) | Throughput vs. direct | Proxy RSS |
| --- | --- | --- | --- |
| 10 | ~15 / ~15 | ~97% | ~12 MB |
| 50 | ~3 / ~2 | ~99% | ~16 MB |
| 200 | ~0.5 / ~1.5 | ~95% | ~24 MB |

Throughput stays within ~5% of a direct connection at 200 concurrent streams, with sub-2ms added per-stream latency once past connection setup. Single-machine loopback, load generator and mock upstream sharing one process — treat exact values as indicative rather than lab-grade.

## Metrics

`GET /metrics` exposes Prometheus-format metrics:

| Metric | Type | Description |
| --- | --- | --- |
| `raggate_requests_total` | Counter | Total requests proxied |
| `raggate_decisions_total{decision}` | Counter | Terminal gate outcomes (labels below) |
| `raggate_confidence_score` | Histogram | Mean logprob scores of actual ANSWER / ABSTAIN / ESCALATE decisions only |
| `raggate_tokens_evaluated` | Histogram | Observed logprob tokens at actual ANSWER / ABSTAIN / ESCALATE decisions only |
| `raggate_withheld_frames_total` | Counter | Processed upstream frames withheld on ABSTAIN/ESCALATE (lookahead plus triggering frame) |
| `raggate_token_savings_total` | Counter | **Deprecated** compatibility alias of withheld frames; never a measure of provider tokens saved |
| `raggate_degenerate_signal_total` | Counter | Streams where the logprob signal was degenerate (mean ≈ 0, likely temperature-0/greedy decoding) and gating was disabled |
| `raggate_no_logprob_signal_total` | Counter | Streams that requested logprobs but received zero — the upstream silently never emitted the field (not a degenerate value, an absent one); gating was inert for the whole stream |
| `raggate_proxy_latency_ms` | Histogram | Request-to-upstream-response-headers latency, including network, not isolated proxy overhead |

### Interpreting gate outcomes

- `ANSWER`: the stream reached EOF with at least `min_tokens` observed logprobs, without triggering a cut or the degeneracy guard. This is not a statement of correctness, completeness of the provider's logprobs, or a guarantee the full generation was delivered by the upstream.
- `ABSTAIN` / `ESCALATE`: an actual threshold-triggered stream cut.
- `NO_SIGNAL`: a parseable payload arrived, logprobs were requested, but none were observed; `UNGATED`: a parseable payload arrived, none were observed, and they were not requested.
- `INSUFFICIENT_SIGNAL`: some logprobs arrived, but the stream ended before the warmup floor; `DEGENERATE_SIGNAL`: the degeneracy guard disabled gating. Both are fail-open passthroughs, not evidence-supported ANSWERs.
- `EMPTY_STREAM`: no parseable JSON payload (e.g. empty stream, unparseable body, only a terminator); `STREAM_ERROR`: transport error in the stream; `UPSTREAM_ERROR`: unsuccessful upstream HTTP status or request failure before receiving headers.

These are metrics labels, not new protocol decision frames: the existing ABSTAIN / ESCALATE wire frame schema is unchanged. An HTTP error body is forwarded without gating, and a final valid JSON frame without its delimiter can now trigger the gate. Outcome counts describe observed terminal events; client cancellations before the interceptor observes a terminal event and requests rejected before proxying may not be counted. The confidence and token histograms deliberately exclude non-decisions so missing evidence does not appear to be perfect confidence. For dashboards, restrict the decision denominator to ANSWER + ABSTAIN + ESCALATE when reporting conditional gate coverage, and report the other outcomes separately when describing total proxy traffic. Historical ANSWER counts included ungated completions; do not compare old and new coverage as like-for-like.

A withheld frame may contain zero, one or many tokens, and its generation already happened upstream. The counter excludes any unprocessed bytes already received in the same HTTP chunk. The proxy does not recover provider billing or cancellation acknowledgement; it cannot infer saved generation from buffer length. Estimating provider-side savings requires matched direct/cut requests and actual provider usage or billing data. Use `raggate_withheld_frames_total` in dashboards; the deprecated legacy counter follows the same count until removed and is **not** token savings.

`GET /healthz` returns `ok` for liveness/readiness probes (no auth, no upstream call). The server drains in-flight requests on `SIGINT`/`SIGTERM` before exiting.

## Known limitations

- **Logprob access is the binding constraint on this whole project, and as of 2026-08-23 it is narrow — but a working free-tier-viable path is confirmed.** Verified live across every upstream this proxy talks to: OpenAI's free tier has no logprobs access at all (GPT-3.5 Turbo only, billing required for anything else), and logprobs are deprecated on OpenAI's GPT-5 reasoning line even for paid accounts. Anthropic's Claude API has never exposed logprobs on any endpoint. Gemini AI Studio (the free-API-key surface) has logprobs disabled on all 50 models probed (`benchmarks/gemini_logprob_probe.py`) — only Vertex AI (GCP billing + OAuth) supports it. Ollama has never returned per-token logprobs. Groq's entire current model catalog hard-rejects the `logprobs` parameter with a 400 across every chat model tested. **xAI's own line dropped it too**: `logprobs`/`top_logprobs` are silently ignored (not rejected) on grok-4.20 and newer, and `grok-3-mini` — the model this project's original benchmark evidence (`benchmarks/signal_decision.md`, `temperature_sweep_eval.py`, the historical Performance numbers below) was measured against — was retired 2026-08-15 and no longer appears in the API's model list; its Groq counterpart (`qwen/qwen3-32b`, used in the paper's Groq evidence trail) was independently deprecated 2026-06-17 for the same reason. **The confirmed working path: `openai/gpt-4o-mini` via OpenRouter** (`https://openrouter.ai/api/v1/chat/completions`) returns real per-token logprobs in the exact OpenAI shape rag-gate already parses — 9/9 live test calls succeeded with zero incremental cost registered against a $0 credit balance, likely a small free-trial allowance rather than a guaranteed-forever free tier. See `benchmarks/signal_decision.md`'s "Reference upstream retired" section for the full comparison table and next steps. **The sweep has since been re-run on this upstream (2026-08-23, n=100): ranking stable across ALL temperatures including 0 (AUROC 0.73–0.82, every CI far above 0.5), τ80 drift 0.72 nats re-confirming temperature normalization on a second model — and no temp-0 collapse on `gpt-4o-mini` (max |logprob| at temp 0 was 1.96, not ≈0), making the grok-3-mini hard-floor verdict provider/model-specific rather than universal. This is one additional data point, not a general "OpenAI-family models never collapse at temp 0" claim — the degenerate guard stays enabled by default precisely because that behavior is not yet known to generalize. Full tables and verdicts in `benchmarks/signal_decision.md`.** The `raggate_no_logprob_signal_total` guard below exists so any future upstream regression like this is visible rather than silent.
- The proxy cannot distinguish "upstream doesn't support logprobs" from "upstream silently ignores the request" by any means other than watching the response: `logprobs: true` (or `generationConfig.responseLogprobs`) is sent, and if a stream completes having produced at least one parseable JSON payload but zero logprobs were ever extracted, rag-gate logs a warning and increments `raggate_no_logprob_signal_total` rather than passing the stream through as a silent, ungated ANSWER. This does not fire when `inject_logprobs = false` was set deliberately (an expected zero-signal case) — only when logprobs were actually requested and never arrived.
- **Ollama's native** `/api/chat` **(NDJSON) is supported as a transport** — `rag-gate` reassembles its newline-delimited stream correctly. Confidence gating, however, is inactive against Ollama: it returns no per-token logprobs on either `/api/chat` or its OpenAI-compat `/v1/chat/completions` layer — the compat request field is silently dropped, and the feature request to add it was [closed as not planned](https://github.com/ollama/ollama/issues/16117) (see also [#13638](https://github.com/ollama/ollama/issues/13638)). With no confidence signal on the wire, the gate no-ops and every Ollama response without logprobs passes through as UNGATED (rather than an evidence-supported ANSWER). The transport is in place, so gating will activate automatically if Ollama ever emits logprobs in the OpenAI shape.
- **Gemini's native API is supported as a third transport** (`streamGenerateContent?alt=sse`, both AI Studio `/v1beta/models/...` and Vertex `/v1beta1/projects/.../publishers/google/models/...` path shapes — the client's path, query, and auth headers are forwarded as-is, so use `x-goog-api-key` for AI Studio or OAuth `Authorization: Bearer` for Vertex). Gating status is asymmetric: every AI Studio model rejects logprobs with "Logprobs is not enabled" — verified live 2026-08-22 against all 50 models (see `benchmarks/gemini_logprob_probe.py`), so against AI Studio the proxy passes through ungated and auto-activates if Google flips the server-side flag. Vertex AI documents logprobs support (`generationConfig.responseLogprobs`), so the gate is *expected* to be live there — the gating logic is covered by synthetic-frame tests, but the Vertex path has not been live-verified through rag-gate yet (no OAuth-credentialed upstream on hand). Non-streaming `generateContent` is rejected (501) — rag-gate gates streams only.
- Not every "OpenAI-compatible" API accepts the auto-injected `logprobs: true` field — Google's Gemini OpenAI-*compat* layer rejects it with a 400. Set `inject_logprobs = false` (or `RAGGATE_INJECT_LOGPROBS=false`) for those upstreams; gating then only fires if the client itself requests logprobs. (The native Gemini route above injects `generationConfig.responseLogprobs` instead — for AI Studio, where no model accepts it today, the same flag disables that injection.)
- **Confidence is temperature-dependent.** Mean token logprob rises toward 0 as sampling temperature drops (at temperature 0 the model always picks the argmax token, whose logprob is near 0). So a pipeline running the upstream at very low temperature will see near-perfect confidence on nearly everything and the gate will rarely fire — calibrate your thresholds at the temperature you actually serve at, and re-calibrate if you change it. (This also means "just retry at a lower temperature" is not a reliable recovery strategy — it inflates the confidence score without necessarily improving the answer; see `benchmarks/`.) The proxy detects the fully-degenerate case: if the running mean is still ≈ 0 after 16 tokens, it logs a warning, increments `raggate_degenerate_signal_total`, and stops gating that stream rather than silently passing everything as ANSWER. Disable with `RAGGATE_DEGENERATE_GUARD=false`. A systematic measurement of how much signal survives at intermediate temperatures is pre-registered in `benchmarks/signal_decision.md` (see `temperature_sweep_eval.py`).
- **All benchmark evidence above (AUROC 0.73–0.85) was measured on short-answer extractive QA (HotpotQA — answers averaging ~3 tokens); it does not generalize to every answer shape.** A same-day pilot (n=100, `openai/gpt-4o-mini` via OpenRouter, temp 0.7) tested two other answer shapes: **GSM8K math word problems** (long multi-step reasoning traces, mean 303 tokens, but an exact-match-scorable final number) held up at **AUROC 0.762 [0.564, 0.932]** — weaker than the short-answer baseline but a real, statistically distinguishable signal. **MS MARCO long-form prose answers** (paragraph-length, scored by keyword recall against gold since there's no exact match for free text) came back at **AUROC 0.541 [0.421, 0.657]** — indistinguishable from chance. So it isn't generation *length* alone that degrades the signal (GSM8K is long and still works); something about open-ended prose answers specifically weakens or erases it, and this pilot can't yet tell whether that's a real domain effect or an artifact of keyword-recall's noisier correctness labels versus GSM8K/HotpotQA's exact match. One data point each, one provider, one temperature — **do not deploy rag-gate against long-form/summarization-style generation and expect the 0.85 AUROC number; recalibrate and re-measure on your own answer shape first.** Raw results: `benchmarks/gsm8k_pilot_results_n100.json`, `benchmarks/longform_pilot_results_n100.json`.
- Escalation routing (automatic retry/reroute to a fallback model on ESCALATE) is not yet implemented — the client currently has to handle that itself, and the evidence so far does not justify building it. Two recovery strategies were evaluated (see `benchmarks/`): a `lower_temperature` retry, which is *mechanistically* disqualified because low temperature inflates the confidence metric without necessarily improving the answer; and **rerouting to a stronger model** (`grok-3-mini`→`grok-4.5`, 45-question low-confidence band), which moved band accuracy 35.6%→42.2% but with **6 fixes against 3 regressions — net +3, McNemar p = 0.51, not significant**. Rerouting is not a free win (it also breaks answers), so neither strategy is currently shipped.
- The stream chunk parser reassembles both SSE events (`\n\n`) and NDJSON lines (`\n`) split across TCP/HTTP chunk boundaries rather than assuming one poll equals one complete frame; covered by dedicated tests, but real-world traffic patterns are inherently broader than any test suite.
- Added-latency overhead and concurrent-stream throughput have been benchmarked (see Performance) on a single machine; sustained multi-node or WAN deployments have not.

## Development

```bash
cargo build
cargo test
```

Requires a working Rust toolchain with a linker (MSVC or the MinGW-w64/GNU toolchain on Windows).