//! Single test in its own integration-test process: all metrics are global.
use bytes::Bytes;
use futures_util::{stream, StreamExt};
use rag_gate::{ConfidenceEvaluator, GatingThresholds, InterceptedStream, Protocol};
use rag_gate::metrics::{
    CONFIDENCE_SCORE, DECISIONS_TOTAL, DEGENERATE_SIGNAL_TOTAL,
    NO_LOGPROB_SIGNAL_TOTAL, TOKENS_EVALUATED, WITHHELD_FRAMES_TOTAL, get_metrics_payload,
};

fn framed(logprobs: &[f64]) -> Bytes {
    let value = serde_json::json!({
        "choices":[{"logprobs":{"content": logprobs.iter()
            .map(|lp| serde_json::json!({"logprob":lp})).collect::<Vec<_>>()}}]
    });
    Bytes::from(format!("data: {value}\n\n"))
}

fn count(label: &str) -> f64 {
    DECISIONS_TOTAL.with_label_values(&[label]).get()
}

async fn run(frames: Vec<Bytes>, protocol: Protocol, requested: bool, min_tokens: usize) -> Vec<Bytes> {
    let source = stream::iter(frames.into_iter().map(Ok::<_, axum::Error>));
    let evaluator = ConfidenceEvaluator::new(GatingThresholds {
        min_tokens,
        ..GatingThresholds::default()
    });
    InterceptedStream::new_with_protocol_and_request(source, evaluator, 4, protocol, requested)
        .map(Result::unwrap)
        .collect()
        .await
}

#[tokio::test]
#[allow(deprecated)]
async fn metrics_describe_observed_gate_outcomes_not_delivery_or_billing() {
    let no_lp = Bytes::from_static(b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n");
    let done = Bytes::from_static(b"data: [DONE]\n\n");
    let ndjson = Bytes::from_static(b"{\"message\":{\"content\":\"hi\"},\"done\":true}\n");
    let gemini = Bytes::from_static(b"data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hi\"}]}}]}\n\n");
    let malformed = Bytes::from_static(b"not json\n\n");

    assert_eq!(run(vec![no_lp.clone(), done.clone()], Protocol::Sse, true, 4).await,
               vec![no_lp.clone(), done.clone()]);
    assert_eq!(count("NO_SIGNAL"), 1.);
    assert_eq!(NO_LOGPROB_SIGNAL_TOTAL.get(), 1.);
    assert_eq!(run(vec![ndjson.clone()], Protocol::Ndjson, false, 4).await, vec![ndjson]);
    assert_eq!(count("UNGATED"), 1.);
    assert_eq!(run(vec![gemini.clone()], Protocol::Gemini, true, 4).await, vec![gemini]);
    assert_eq!(count("NO_SIGNAL"), 2.);
    assert_eq!(NO_LOGPROB_SIGNAL_TOTAL.get(), 2.);
    assert_eq!(run(vec![done.clone(), malformed.clone()], Protocol::Sse, true, 4).await,
               vec![done.clone(), malformed]);
    assert!(run(vec![], Protocol::Sse, true, 4).await.is_empty());
    assert_eq!(count("EMPTY_STREAM"), 2.);
    assert_eq!(NO_LOGPROB_SIGNAL_TOTAL.get(), 2.);

    let short = framed(&[-3.]);
    assert_eq!(run(vec![short.clone()], Protocol::Sse, true, 4).await, vec![short]);
    assert_eq!(count("INSUFFICIENT_SIGNAL"), 1.);
    let greedy = framed(&[-0.0001; 16]);
    assert_eq!(run(vec![greedy.clone()], Protocol::Sse, true, 4).await, vec![greedy]);
    assert_eq!(count("DEGENERATE_SIGNAL"), 1.);
    assert_eq!(DEGENERATE_SIGNAL_TOTAL.get(), 1.);
    assert_eq!(count("ANSWER"), 0.);
    assert_eq!(CONFIDENCE_SCORE.get_sample_count(), 0);
    assert_eq!(TOKENS_EVALUATED.get_sample_count(), 0);

    // Four scored tokens in one frame, not four frames. A valid EOF frame
    // without delimiter still counts as observed evidence.
    let high = framed(&[-0.1; 4]);
    let undelimited = high.slice(..high.len()-2);
    assert_eq!(run(vec![undelimited.clone()], Protocol::Sse, true, 4).await, vec![undelimited]);
    assert_eq!(count("ANSWER"), 1.);
    assert_eq!(CONFIDENCE_SCORE.get_sample_count(), 1);
    assert_eq!(TOKENS_EVALUATED.get_sample_sum(), 4.);

    // A metadata frame + a frame of three low logprobs + the triggering
    // frame containing two logprobs. All three frames were received, so
    // withheld is 3 (not 5 tokens, and no claim about provider savings).
    let mut coalesced = no_lp.to_vec();
    coalesced.extend_from_slice(&framed(&[-2.;3]));
    coalesced.extend_from_slice(&framed(&[-2.;2]));
    coalesced.extend_from_slice(&done); // already received but not processed
    let output = run(vec![Bytes::from(coalesced)], Protocol::Sse, true, 4).await;
    assert_eq!(output.len(), 1);
    assert!(String::from_utf8_lossy(&output[0]).contains("ABSTAIN"));
    assert_eq!(count("ABSTAIN"), 1.);
    assert_eq!(TOKENS_EVALUATED.get_sample_sum(), 9.);
    assert_eq!(WITHHELD_FRAMES_TOTAL.get(), 3.);
    assert_eq!(rag_gate::metrics::TOKEN_SAVINGS_TOTAL.get(), 3.);
    let output = run(vec![framed(&[-0.8;4])], Protocol::Sse, true, 4).await;
    assert!(String::from_utf8_lossy(&output[0]).contains("ESCALATE"));
    assert_eq!(count("ESCALATE"), 1.);
    assert_eq!(WITHHELD_FRAMES_TOTAL.get(), 4.);

    // Errors must not turn into ANSWER when polled again.
    let source = stream::iter(vec![Ok(high), Err(axum::Error::new(std::io::Error::other("test error")))]);
    let mut interceptor = InterceptedStream::new(source, ConfidenceEvaluator::new(GatingThresholds::default()), 4);
    assert!(interceptor.next().await.unwrap().is_err());
    assert!(interceptor.next().await.is_none());
    assert_eq!(count("STREAM_ERROR"), 1.);
    assert_eq!(count("ANSWER"), 1.);
    assert_eq!(CONFIDENCE_SCORE.get_sample_count(), 3);
    let payload = get_metrics_payload();
    assert!(payload.contains("raggate_withheld_frames_total 4"));
    assert!(payload.contains("DEPRECATED: processed upstream frames withheld"));
}
