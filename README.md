# rag-gate

[![Published crate](https://img.shields.io/crates/v/rag-gate?color=007B68)](https://crates.io/crates/rag-gate)
[![CI](https://github.com/ajanm007/rag-gate/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/ajanm007/rag-gate/actions/workflows/ci.yml)

**A confidence gate for streaming LLM responses.**

A lightweight Rust proxy that reads token logprobs as the model generates. Continue confident streams or cut them with an `ESCALATE` / `ABSTAIN` decision. No second model call, judge model or retrieval-score threshold.

[Keyless quickstart](#try-it-without-an-api-key) · [Calibrate](#calibrate-on-your-workload) · [Evidence](#evidence-where-the-signal-works-and-where-it-doesnt) · [Metrics](#observability-repository-source)

```bash
cargo install rag-gate --version 0.3.0 --locked
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/stream-gate-dark.svg">
    <img src="docs/readme/stream-gate-light.svg" width="680" alt="Measured local mock demo, published rag-gate 0.3.0: the high-confidence stream passes ten content frames and data DONE; the low-confidence stream emits one ABSTAIN decision frame at four observed tokens, mean logprob minus 2.75 against the minus 1.2 threshold, and zero content frames.">
  </picture>
</p>

*Actual wire outcomes from the [local keyless demo](#try-it-without-an-api-key). Synthetic upstream, no provider calls.*

**~0.2–0.4 ms added p50** in historical loopback benchmarks across 200 short mock responses ([performance](#performance)). A cut can suppress buffered frames, not text already delivered; it does not guarantee reduced provider billing. Missing or degenerate logprobs cause passthrough; logprob is not probability of factual correctness. Calibrate on your own workload before deployment.

## Try it without an API key

The published crate **0.3.0** contains the streaming proxy and calibration endpoint. The repository's `master` also has an offline `evaluate` CLI and more precise terminal metrics; those changes are **not in the published 0.3.0 crate**. This example uses the published binary with the repository's canned SSE mock, not a live LLM.

Install with a Rust toolchain (Linux requires a linker, `pkg-config` and OpenSSL development headers; the CI toolchain is Rust 1.101.0).

**Terminal 1 — start the included mock upstream:**

```bash
git clone https://github.com/ajanm007/rag-gate.git
cd rag-gate
MOCK_LISTEN_ADDR=127.0.0.1:8090 cargo run --release --locked \
  --manifest-path examples/mock-upstream/Cargo.toml
```

**Terminal 2 — install and start the published proxy:**

```bash
cargo install rag-gate --version 0.3.0 --locked
RAGGATE_LISTEN_ADDR=127.0.0.1:8080 \
RAGGATE_UPSTREAM_URL=http://127.0.0.1:8090 \
rag-gate
```

**Terminal 3 — see a real threshold-triggered cut:**

```bash
curl -N -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -H 'x-mock-profile: low' -d '{}'
```

Actual output with the default thresholds:

```text
data: {"rag_gate_decision":"ABSTAIN","confidence_score":-2.75,"tokens_evaluated":4,"threshold_used":-1.2}
```

Change the header to `x-mock-profile: high` to see all 10 canned content frames followed by `data: [DONE]`, with no extra ANSWER frame. Both profiles use synthetic logprobs: this tests the proxy's behavior, not model quality or cost savings. Package installation/build needs network access; these requests do not leave your machine. Stop both processes with Ctrl+C when finished.

The checkout also includes a Docker Compose demo configured with the mock service hostname (`mock-upstream`). Its container build was not re-tested for this README revision. The current source rejects literal loopback/private upstream URLs, so the loopback command for the **published** binary above is not a source-build demo. Docker Compose publishes ports 8080 and 8090 on the host; restrict access if running it outside a trusted development environment.

## Connect a real upstream

Run the proxy with a configured, trusted upstream URL, then send your existing streaming request to the proxy instead. Example using the August 2026 verified reference upstream (credentials and provider access required; provider charges may apply):

```bash
RAGGATE_LISTEN_ADDR=127.0.0.1:8080 \
RAGGATE_UPSTREAM_URL=https://openrouter.ai/api \
rag-gate
```

```bash
curl -N -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $OPEN_ROUTER_KEY" \
  -H 'content-type: application/json' \
  -d '{"model":"openai/gpt-4o-mini","messages":[{"role":"user","content":"What is the capital of France?"}]}'
```

The proxy appends the endpoint path to the base URL (do not include `/v1/chat/completions` in `RAGGATE_UPSTREAM_URL`) and injects `stream: true` and, by default, `logprobs: true`. Provider-specific authentication headers are forwarded. The supported transports and the historically measured provider/model compatibility are described [below](#provider-compatibility). Verify that your specific upstream actually returns logprobs before relying on the gate.

**Client integration:** process the custom `rag_gate_decision` SSE/NDJSON payload before assuming each frame is a standard provider completion. For a cut, mark the partial answer accordingly; there may be no standard `[DONE]` marker. If partial text was already forwarded, your application must decide whether to discard it. The proxy does not automatically retry or reroute models.

## How it works

At each complete stream frame, rag-gate extracts token-level logprobs and updates a running arithmetic mean:

```text
confidence = sum(observed token logprobs) / number of observed logprobs

confidence >= answer_alpha                  ANSWER    (continue)
abstain_beta <= confidence < answer_alpha   ESCALATE  (cut)
confidence < abstain_beta                    ABSTAIN   (cut)
```

A minimum-token warmup (default `4`) postpones cuts until there is enough observed signal; a small lookahead buffer lets the gate withhold frames around the first evaluation. The parser reassembles SSE events or NDJSON lines split across network chunks. The degenerate-signal guard disables gating if the running mean remains near zero after the guard's 16-token warmup. This catches an observed greedy-decoding artifact on certain models, not all types of unreliable confidence.

The default cutoffs (`alpha = -0.5`, `beta = -1.2`) are examples, not universally valid operating points. `ANSWER` is continuation based on the observed signal, not a verified-correct final answer.

## Configuration

Environment variables override `rag-gate.toml` in the working directory. The non-section keys are at the top level of the TOML:

```toml
inject_logprobs = true
max_body_bytes = 2097152
connect_timeout_secs = 10

[proxy]
listen_addr = "127.0.0.1:8080"
upstream_url = "https://api.openai.com"

[thresholds]
answer_alpha = -0.5
abstain_beta = -1.2
min_tokens = 4
degenerate_guard = true
```

| Environment variable | Configuration |
| --- | --- |
| `RAGGATE_CONFIG` | TOML path (default: `rag-gate.toml`) |
| `RAGGATE_LISTEN_ADDR` | `proxy.listen_addr` (binary default: `0.0.0.0:8080`) |
| `RAGGATE_UPSTREAM_URL` | `proxy.upstream_url` |
| `RAGGATE_ANSWER_ALPHA` | `thresholds.answer_alpha` |
| `RAGGATE_ABSTAIN_BETA` | `thresholds.abstain_beta` |
| `RAGGATE_MIN_TOKENS` | `thresholds.min_tokens` (1 removes the warmup) |
| `RAGGATE_DEGENERATE_GUARD` | `thresholds.degenerate_guard` |
| `RAGGATE_INJECT_LOGPROBS` | `inject_logprobs` (false for upstreams rejecting the injected field) |
| `RAGGATE_MAX_BODY_BYTES` | `max_body_bytes` (default 2 MiB) |
| `RAGGATE_CONNECT_TIMEOUT_SECS` | `connect_timeout_secs` (default 10 s; not a total-stream deadline) |

Incoming headers except hop-by-hop headers (and host/content length, which the HTTP client sets) pass upstream, including provider auth headers such as `api-key` and `x-goog-api-key`. There is no built-in client authentication or TLS listener: use loopback for local testing, and put authentication/TLS/network access controls in front of any shared deployment. Only configure an upstream you trust with incoming credentials.

## Calibrate on your workload

`POST /v1/rag-gate/calibrate` accepts labeled answers with token logprobs and a target coverage. It chooses the confidence cutoff of the highest-scoring target fraction of examples and a heuristic lower cutoff for abstention. This is an empirical threshold selection, not a statistical risk guarantee.

While the example proxy is running (no upstream request is made):

```bash
curl -sS -X POST http://127.0.0.1:8080/v1/rag-gate/calibrate \
  -H 'content-type: application/json' \
  -d '{
    "target_coverage": 0.5,
    "samples": [
      {"correct": true,  "logprobs": [-0.1, -0.1]},
      {"correct": true,  "logprobs": [-0.2, -0.2]},
      {"correct": false, "logprobs": [-1.5, -1.5]},
      {"correct": false, "logprobs": [-2.0, -2.0]}
    ]
  }'
```

Output on the published 0.3.0 crate (rounded for display):

```json
{
  "optimal_alpha": -0.2,
  "optimal_beta": -0.9,
  "aurc_at_target_coverage": 0.145833,
  "abstain_rate": 0.5,
  "escalation_rate": 0.0
}
```

These four invented samples only illustrate the API. Despite its field name, `aurc_at_target_coverage` integrates the risk-coverage curve over the full coverage range. Ties can cause realized threshold coverage to exceed the target.

For a real workload:

1. Collect labeled responses at the model, sampling settings and task you intend to serve.
2. Choose candidate thresholds on a calibration split. Set them with `RAGGATE_ANSWER_ALPHA` and `RAGGATE_ABSTAIN_BETA` (calibration does not change live configuration automatically).
3. Test on **separate held-out requests**, including the actual streaming cuts and resulting partial-answer handling. Full-answer confidence ranking is not the same experiment as acting on a running prefix. Report coverage, error rate among answered cases, incorrect cuts, and end-to-end latency; measure provider usage separately if claiming savings.

### Offline evaluation (repository source)

The repository's CLI shares threshold search and risk-coverage math with the HTTP endpoint; **build from source**, as the published 0.3.0 binary predates this command.

```bash
cd rag-gate
cargo run --release --locked -- evaluate \
  --dataset benchmarks/gsm8k_pilot_results_n100.json --target-coverage 0.8
```

This reads stored records and produces a risk/coverage report; it never starts the server or contacts a model. On the checked-in file, it reports 80/100 answered, risk 0.0375 (3 wrong out of 80 answered) and AURC 0.0246. Add `--json` for machine-readable output. The input is a `{"results":[...]}` object or bare array of records with at least `confidence` (mean logprob) and `correct` (boolean); other fields are ignored.

The checked-in pilot is not an independent held-out evaluation of the chosen thresholds: the CLI chooses and scores cutoffs on the same input records. Use separate calibration and test sets to assess real deployment performance.

To obtain your own records, [`benchmarks/live_eval.py`](benchmarks/live_eval.py) can call an OpenAI-compatible provider for a question/gold-answer dataset, then invoke the source-built evaluator. That script **makes real API calls** and exact-match labels (trim + lowercase) can mark valid alternative answers wrong. See [benchmark methods](benchmarks/README.md) before interpreting the results.

## Evidence: where the signal works and where it doesn't

The archived experiments evaluate whether **completed answer** mean logprob ranks correct above incorrect answers. These are historical, provider/model-specific results, not a measurement of online gate effectiveness or a new experimental run.

| Experiment | Historical result | Limitation |
| --- | --- | --- |
| HotpotQA, Grok 3 Mini, 0.5–1.0 temperature | AUROC 0.820–0.844 (n=99–100/cell) | Closed-book short answers; model retired in Aug 2026; temp-0 hard floor and reasoning-on degradation |
| HotpotQA, GPT-4o-mini via OpenRouter, 0.0–1.0 temperature | AUROC 0.728–0.822 (n=100/cell) | Closed-book short answers; thresholds drifted 0.72 nats across nonzero serving temperatures |
| GSM8K, GPT-4o-mini, T=0.7 | AUROC 0.762, 95% CI [0.564, 0.932] (n=100) | Numerically scored final answers; only seven incorrect examples |
| MS MARCO long-form, GPT-4o-mini, T=0.7 | AUROC 0.541, 95% CI [0.421, 0.657] (n=100) | Keyword-recall labels; indistinguishable from chance in this pilot |
| Low-confidence reroute, Grok 3 Mini → Grok 4.5 | 6 fixes, 3 regressions (45 answered reroutes); paired McNemar p=0.508 | No significant improvement; five reroute requests timed out |

Sources: [temperature protocol and sweeps](benchmarks/signal_decision.md), [GSM8K raw results](benchmarks/gsm8k_pilot_results_n100.json), [long-form raw results](benchmarks/longform_pilot_results_n100.json), [reroute methods/results](benchmarks/README.md).

The takeaway is narrower than “logprob detects hallucinations.” It is a useful short-answer ranking signal in those experiments; it may fail on reasoning-heavy or open-ended tasks. Operating thresholds are not portable. In particular, the observed temperature-0 collapse was specific to the historical Grok upstream: it did not occur in the GPT-4o-mini sweep. Lowering temperature can change confidence without improving correctness. Automatic escalation routing and robust confidence aggregation are not shipped.

### Provider compatibility

| Transport | Request shape | Historical evidence (Aug 2026) |
| --- | --- | --- |
| OpenAI-compatible SSE | `POST /v1/chat/completions` | GPT-4o-mini via OpenRouter returned logprobs and triggered the gate in a live check. Provider access/pricing can change; no current free-tier claim. |
| Ollama NDJSON | `POST /api/chat` | Mock transport tested; Ollama did not emit logprobs in the observed API ([feature issue](https://github.com/ollama/ollama/issues/16117)), so gating was inert. |
| Gemini native SSE | `streamGenerateContent?alt=sse`, AI Studio or Vertex path | Synthetic gating tested; 50 AI Studio models rejected logprob requests in the historical probe. Vertex documented support but was not live-verified through rag-gate. Non-streaming `generateContent` is unsupported. |

The [dated provider probe and compatibility table](benchmarks/signal_decision.md#reference-upstream-retired-grok-3-mini-is-gone-2026-08-23) covers historical OpenAI, Anthropic, Groq, xAI, Gemini and OpenRouter checks with verification limits. Some upstreams reject the injected field; disable injection for those (`RAGGATE_INJECT_LOGPROBS=false`), accepting that without actual returned logprobs the gate cannot act. Do not infer support or safety from an HTTP 200 alone.

## Performance

Historical single-machine loopback measurements, release build, local mock SSE upstream, 20-token responses and 200 requests:

| Percentile | Added overhead |
| --- | --- |
| p50 | ~0.2–0.4 ms |
| p99 | ~3.6–4.0 ms |

Historical concurrent-stream benchmark (15 ms inter-token delay, best of three interleaved direct-vs-proxied runs):

| Concurrent streams | Added p50 / p99 (ms) | Throughput vs. direct | Proxy RSS |
| --- | --- | --- | --- |
| 10 | ~15 / ~15 | ~97% | ~12 MB |
| 50 | ~3 / ~2 | ~99% | ~16 MB |
| 200 | ~0.5 / ~1.5 | ~95% | ~24 MB |

Source: [throughput benchmark implementation](examples/throughput_bench.rs) and historical project measurements. These are indicative local mock measurements, not a production SLA or live-provider latency. A remote deployment adds network hops; multi-node/WAN behavior and current-master performance were not re-measured here. The existing throughput harness uses a literal loopback upstream, which the current source's URL guard rejects; that harness needs review before a fresh source-build measurement.

## Observability (repository source)

`GET /metrics` exposes Prometheus metrics. **The table below describes repository master, not the older published 0.3.0 metrics.** Early versions counted some ungated completions as ANSWER and used the misleading `raggate_token_savings_total` name.

| Metric | Type | Interpretation |
| --- | --- | --- |
| `raggate_requests_total` | Counter | Requests proxied |
| `raggate_decisions_total{decision}` | Counter | Observed terminal outcomes (see below) |
| `raggate_confidence_score` | Histogram | Mean observed logprob for actual gate outcomes |
| `raggate_tokens_evaluated` | Histogram | Observed scored tokens at actual gate outcomes |
| `raggate_withheld_frames_total` | Counter | Processed buffered/triggering frames withheld on cuts |
| `raggate_token_savings_total` | Counter | Deprecated alias of withheld frames in master; **not provider tokens saved** |
| `raggate_degenerate_signal_total` | Counter | Detected degenerate confidence; gating disabled |
| `raggate_no_logprob_signal_total` | Counter | Logprobs requested but absent from a parseable stream |
| `raggate_proxy_latency_ms` | Histogram | Request-to-upstream-response-headers latency, including network |

### Interpreting terminal outcomes

- `ANSWER`: the stream reached EOF with at least the warmup number of observed logprobs, no cut and no degeneracy guard. Not correctness, guaranteed completeness or verified provider delivery.
- `ABSTAIN` / `ESCALATE`: a threshold-triggered cut.
- `NO_SIGNAL` / `UNGATED`: parseable stream, zero logprobs observed, requested / not requested respectively.
- `INSUFFICIENT_SIGNAL` / `DEGENERATE_SIGNAL`: some evidence below warmup / degenerate signal. These and the preceding two outcomes are fail-open passthroughs.
- `EMPTY_STREAM`: no parseable JSON payload; `STREAM_ERROR`: stream transport failure; `UPSTREAM_ERROR`: unsuccessful HTTP status or request failure before headers.

Only ABSTAIN/ESCALATE emit the custom cut frame; the remaining labels are metrics. Confidence and token histograms exclude non-decisions. For conditional gate coverage use ANSWER / (ANSWER + ABSTAIN + ESCALATE), with other outcomes reported separately; do not compare against old ANSWER counts as like-for-like. Client cancellation before a terminal event and early request rejection may not be counted.

A withheld frame can have zero, one or multiple tokens, and it already arrived from upstream. Unprocessed bytes in the same HTTP chunk are excluded. Neither the old nor new counter establishes provider cancellation or billing savings. Such claims require matched direct/cut requests and actual provider usage or billing records.

`GET /healthz` returns `ok` without contacting the provider (process health only, not upstream readiness). SIGINT and SIGTERM drain in-flight requests before exit.

## Development

From a checkout:

```bash
cargo test --locked --all-targets
cargo test --locked --all-targets --manifest-path examples/mock-upstream/Cargo.toml
```

See [CI](.github/workflows/ci.yml) and [MIT license](LICENSE).
