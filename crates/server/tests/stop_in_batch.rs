//! A stop string that completes in the MIDDLE of a batch of committed tokens ends the reply at the token that completed it. A drafted
//! round commits up to 8 tokens at once; the reply task pushes them one at a time through the decoder, the splitters and the stop matcher,
//! so `usage.completion_tokens` and the returned `token_ids` are the serial reply's whatever the round's size, and with no stop string
//! the per-token push changes no byte of the reply.
//!
//! The engine here is the real `gb_engine::Engine` over a backend that answers a fixed token script by position (like the other tests'
//! scripted backends) and a drafter that proposes the script's next tokens, so `block - 1` drafts per round are all accepted and a round
//! commits `block` tokens. `block == 1` is the serial reference (drafting off). The chat format is GLM's, whose generation prompt ends
//! `<think>`: a reply starts in reasoning and the `</think>` token of the script ends it, so the splitter is in play.

mod common;

use common::{http, sse, Opts};
use gb_engine::mock::MockBackend;
use gb_engine::{Backend, Drafter, Engine, EngineConfig, ImageSpan, PrefillStep, RowOutput, RowRequest, ServeEngine};
use gb_sampling::Sampling;
use gb_sched::{Admission, CostModel, ModelMemory};
use gb_server::tokenizer::Tok;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

/// `</think>` in the mock tokenizer (an added token that decodes to text and closes the reasoning block).
const THINK_CLOSE: u32 = 264;
/// The reply after the `</think>`. Generated token `i` of the script is `script[i]`: `script[0]` (the prefill's) is `</think>`, so
/// token 1 is `A`, token 2 `o`, token 3 `B`, token 4 `C`; with 4 tokens a round the first round commits tokens 1..=4, the second 5..=8.
const TEXT: &str = "AoBCDEFGHIJKLMNOPQRS";

fn script() -> Vec<u32> {
    std::iter::once(THINK_CLOSE).chain(TEXT.bytes().map(u32::from)).collect()
}

/// The same with a thought in front: `th</think>` then the text (tokens 0, 1 are the reasoning).
fn script_with_reasoning() -> Vec<u32> {
    [u32::from(b't'), u32::from(b'h')].into_iter().chain(script()).collect()
}

/// A model folder that selects the GLM chat format (the mock tokenizer, GLM's template and config head) with an end-of-turn id the mock
/// never produces, so a reply runs to its `max_tokens` or its stop string.
fn glm_dir() -> PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let fx = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let dir = std::env::temp_dir().join(format!("rexl3-stop-in-batch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(fx.join("mock_model/tokenizer.json"), dir.join("tokenizer.json")).unwrap();
        std::fs::copy(fx.join("glm53_chat_template.jinja"), dir.join("chat_template.jinja")).unwrap();
        std::fs::copy(fx.join("glm53_config_head.json"), dir.join("config.json")).unwrap();
        std::fs::write(dir.join("generation_config.json"), "{\"eos_token_id\": [100000], \"temperature\": 1.0}").unwrap();
        dir
    })
    .clone()
}

/// Answers `script[i]` for the row that predicts generated token `i` (the prefill's last row predicts token 0, the row at prompt position
/// `prompt_len + j` predicts token `j + 1`); every other row, and every row past the script, is the CPU mock's own.
struct ScriptBackend {
    inner: MockBackend,
    script: Vec<u32>,
    prompt_len: Arc<AtomicUsize>,
}

impl ScriptBackend {
    fn at(&self, i: usize, fallback: RowOutput) -> RowOutput {
        match self.script.get(i) {
            Some(&t) => RowOutput { ids: vec![t], values: vec![30.0] },
            None => fallback,
        }
    }
}

impl Backend for ScriptBackend {
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        let r = self.inner.prefill(slot, start, tokens, candidates);
        self.prompt_len.store(start as usize + tokens.len(), Relaxed);
        self.at(0, r)
    }
    fn prefill_slice(&mut self, slot: usize, prompt: &[u32], images: &[ImageSpan], done: usize, candidates: usize) -> PrefillStep {
        let mut step = self.inner.prefill_slice(slot, prompt, images, done, candidates);
        if let Some(row) = step.row.take() {
            self.prompt_len.store(prompt.len(), Relaxed);
            step.row = Some(self.at(0, row));
        }
        step
    }
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        let plen = self.prompt_len.load(Relaxed);
        let outs = self.inner.step(reqs, candidates);
        outs.into_iter()
            .zip(reqs)
            .map(|(rows, req)| {
                rows.into_iter().enumerate().map(|(j, r)| self.at(req.first_position as usize + j + 1 - plen, r)).collect()
            })
            .collect()
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        self.inner.commit(slot, keep)
    }
    fn commit_path(&mut self, slot: usize, path: &[usize]) {
        self.inner.commit_path(slot, path)
    }
    fn release(&mut self, slot: usize) {
        self.inner.release(slot)
    }
}

/// Proposes the script's next tokens (right every time), at most `drafts` of them.
struct ScriptDrafter {
    script: Vec<u32>,
    prompt_len: Arc<AtomicUsize>,
    drafts: usize,
}

impl Drafter for ScriptDrafter {
    fn propose(&mut self, tokens: &[u32], _: &Sampling, max: usize) -> Vec<u32> {
        let generated = tokens.len() - self.prompt_len.load(Relaxed);
        let end = (generated + max.min(self.drafts)).min(self.script.len());
        self.script.get(generated..end).map(<[u32]>::to_vec).unwrap_or_default()
    }
}

/// A server whose engine commits `block` tokens a round (1: one at a time, no drafting) of the reply `reply`.
fn server_of(block: usize, reply: Vec<u32>) -> common::Server {
    let dir = glm_dir();
    let vocab = Tok::from_dir(&dir).unwrap().vocab;
    let make = Arc::new(move || {
        let reply = reply.clone();
        let mm = ModelMemory { weights_bytes: 0, kv_bytes_per_token: 1024, state_bytes_per_slot: 1 << 20, activation_reserve: 0 };
        let admission = Admission::new(1u64 << 30, 0, mm, 1).unwrap();
        let prompt_len = Arc::new(AtomicUsize::new(0));
        let backend = ScriptBackend {
            inner: MockBackend::new(vocab, 1, gb_engine::mock::Fault::None),
            script: reply.clone(),
            prompt_len: prompt_len.clone(),
        };
        let drafter_len = prompt_len.clone();
        let engine = Engine::new(
            backend,
            admission,
            EngineConfig { max_rows: 64, max_drafts: 7, cost: CostModel::from_table(vec![(1, 1.0), (64, 1.0)]), drafting: block > 1 },
            Box::new(move || {
                Box::new(ScriptDrafter { script: reply.clone(), prompt_len: drafter_len.clone(), drafts: block - 1 }) as Box<dyn Drafter>
            }),
        );
        Box::new(engine) as Box<dyn ServeEngine>
    });
    common::start(Opts { slots: 1, dir: Some(dir), engine: Some(make), reasoning_unverified: true, ..Default::default() })
}

fn server(block: usize) -> common::Server {
    server_of(block, script())
}

fn body(stream: bool, stop: Option<&str>) -> Value {
    let mut b = json!({
        "model": "mock",
        "messages": [{"role": "user", "content": "What is 2+2?"}],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": stream,
        "return_token_ids": true,
        "stream_options": {"include_usage": true}
    });
    if let Some(s) = stop {
        b["stop"] = json!([s]);
    }
    b
}

/// What a reply reports.
#[derive(Debug, PartialEq)]
struct Reply {
    content: String,
    reasoning: String,
    finish: String,
    completion_tokens: u64,
    reasoning_tokens: u64,
    ids: Vec<u64>,
}

fn ids_of(v: &Value) -> Vec<u64> {
    v.as_array().map(|a| a.iter().map(|x| x.as_u64().unwrap()).collect()).unwrap_or_default()
}

fn ask(s: &common::Server, stop: Option<&str>) -> Reply {
    let (code, text) = http(s.port, "POST", "/v1/chat/completions", Some(&body(false, stop)));
    assert_eq!(code, 200, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    let c = &v["choices"][0];
    Reply {
        content: c["message"]["content"].as_str().unwrap_or("").to_string(),
        reasoning: c["message"]["reasoning_content"].as_str().unwrap_or("").to_string(),
        finish: c["finish_reason"].as_str().unwrap().to_string(),
        completion_tokens: v["usage"]["completion_tokens"].as_u64().unwrap(),
        reasoning_tokens: v["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64().unwrap(),
        ids: ids_of(&c["token_ids"]),
    }
}

/// The same request streamed: the deltas concatenated, the ids of the chunks that carry them, the usage of the last chunk.
fn ask_streamed(s: &common::Server, stop: Option<&str>) -> Reply {
    let (code, text) = http(s.port, "POST", "/v1/chat/completions", Some(&body(true, stop)));
    assert_eq!(code, 200, "{text}");
    let mut r = Reply { content: String::new(), reasoning: String::new(), finish: String::new(), completion_tokens: 0, reasoning_tokens: 0, ids: vec![] };
    for chunk in sse(&text) {
        if let Some(c) = chunk["choices"].get(0) {
            r.content.push_str(c["delta"]["content"].as_str().unwrap_or(""));
            r.reasoning.push_str(c["delta"]["reasoning_content"].as_str().unwrap_or(""));
            r.ids.extend(ids_of(&c["token_ids"]));
            if let Some(f) = c["finish_reason"].as_str() {
                r.finish = f.to_string();
            }
        }
        if let Some(n) = chunk["usage"]["completion_tokens"].as_u64() {
            r.completion_tokens = n;
            r.reasoning_tokens = chunk["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64().unwrap_or(0);
        }
    }
    r
}

fn script_ids(n: usize) -> Vec<u64> {
    script()[..n].iter().map(|&t| u64::from(t)).collect()
}

#[test]
fn a_stop_string_completed_by_the_second_token_of_a_round_ends_the_reply_at_that_token() {
    // token 2 is `o`, the second token of the first round (tokens 1..=4)
    let (serial, drafted) = (server(1), server(4));
    let want = ask(&serial, Some("o"));
    assert_eq!((want.content.as_str(), want.finish.as_str(), want.completion_tokens), ("A", "stop", 3), "{want:?}");
    assert_eq!(want.ids, script_ids(3));
    let got = ask(&drafted, Some("o"));
    assert_eq!(got, want, "a 4-token round must report the serial reply");
    // the engine did commit a round of 4 (3 drafts accepted): the test is not the serial path twice
    drafted.wait(std::time::Duration::from_secs(5), "the finished request's counters", |s| s.in_flight() == 0);
    // (the engine may run a further round before the stop's cancel reaches it)
    let (d, a) = (drafted.metric(|m| &m.drafted), drafted.metric(|m| &m.accepted));
    assert!(d >= 3 && a == d, "drafted {d}, accepted {a}");
    assert_eq!(serial.metric(|m| &m.drafted), 0);
    let streamed = ask_streamed(&drafted, Some("o"));
    assert_eq!((streamed.content.as_str(), streamed.finish.as_str(), streamed.completion_tokens), ("A", "stop", 3), "{streamed:?}");
    assert_eq!(streamed.ids, script_ids(3));
}

/// The case the second-token test cannot tell from the old behaviour: the stop completes at the THIRD token of a four-token round. The
/// reply and its counts are the serial reply's, not the round's: `completion_tokens` and the ids stop at the completing token, and the
/// reasoning count is of what was generated before the stop, not of the whole batch.
#[test]
fn a_stop_string_completed_by_the_third_token_of_a_round_counts_only_what_was_generated_up_to_it() {
    // the plain script: token 3 is `B` (tokens 1..=4 are `A o B C`)
    let (serial, drafted) = (server(1), server(4));
    let want = ask(&serial, Some("B"));
    assert_eq!((want.content.as_str(), want.finish.as_str(), want.completion_tokens), ("Ao", "stop", 4), "{want:?}");
    assert_eq!(want.ids, script_ids(4));
    assert_eq!(ask(&drafted, Some("B")), want, "a 4-token round must report the serial reply");
    assert_eq!(ask_streamed(&drafted, Some("B")), want);
    // with a thought in front the tokens are `t h </think> A o B C D ...`: `A` is the THIRD token of the first round (tokens 1..=4 are
    // `h </think> A o`); the thought is `t h` and the `</think>` that closes it (3 tokens, the serial reply's count), whatever the round
    // committed after the stop's text
    let (serial, drafted) = (server_of(1, script_with_reasoning()), server_of(4, script_with_reasoning()));
    let want = ask(&serial, Some("A"));
    assert_eq!((want.reasoning.as_str(), want.content.as_str(), want.finish.as_str()), ("th", "", "stop"), "{want:?}");
    assert_eq!(want.completion_tokens, 4);
    assert_eq!(want.reasoning_tokens, 3, "{want:?}");
    let got = ask(&drafted, Some("A"));
    assert_eq!((got.completion_tokens, got.reasoning_tokens), (4, 3), "{got:?}");
    assert_eq!(got, want);
    assert_eq!(ask_streamed(&drafted, Some("A")), want);
}

#[test]
fn a_stop_string_completed_by_the_last_token_of_a_round_is_unchanged() {
    // token 4 is `C`, the last token of the first round
    let (serial, drafted) = (server(1), server(4));
    let want = ask(&serial, Some("C"));
    assert_eq!((want.content.as_str(), want.finish.as_str(), want.completion_tokens), ("AoB", "stop", 5), "{want:?}");
    assert_eq!(want.ids, script_ids(5));
    assert_eq!(ask(&drafted, Some("C")), want);
    assert_eq!(ask_streamed(&drafted, Some("C")).content, "AoB");
    // a stop in the second round: token 6 is `E`, the second token of tokens 5..=8
    let want = ask(&serial, Some("E"));
    assert_eq!((want.content.as_str(), want.completion_tokens), ("AoBCD", 7), "{want:?}");
    assert_eq!(ask(&drafted, Some("E")), want);
}

#[test]
fn a_stop_string_of_two_characters_ends_at_its_last_token_across_and_inside_rounds() {
    // `CD` is tokens 4 and 5: the first round's last and the second round's first
    let (serial, drafted) = (server(1), server(4));
    let want = ask(&serial, Some("CD"));
    assert_eq!((want.content.as_str(), want.completion_tokens), ("AoB", 6), "{want:?}");
    assert_eq!(ask(&drafted, Some("CD")), want);
    // `BC` inside one round (tokens 3, 4)
    let want = ask(&serial, Some("BC"));
    assert_eq!((want.content.as_str(), want.completion_tokens), ("Ao", 5), "{want:?}");
    assert_eq!(ask(&drafted, Some("BC")), want);
}

#[test]
fn without_a_stop_string_a_four_token_round_replies_exactly_as_one_token_rounds_do() {
    let (serial, drafted) = (server_of(1, script_with_reasoning()), server_of(4, script_with_reasoning()));
    let want = ask(&serial, None);
    assert_eq!(want.finish, "length");
    assert_eq!(want.completion_tokens, 16);
    assert_eq!(want.ids, script_with_reasoning()[..16].iter().map(|&t| u64::from(t)).collect::<Vec<_>>());
    // `</think>` closed the reasoning: what came before it is the reasoning, the text the content
    assert_eq!((want.reasoning.as_str(), want.content.as_str()), ("th", &TEXT[..13]), "{want:?}");
    assert_eq!(ask(&drafted, None), want);
    let streamed = ask_streamed(&drafted, None);
    assert_eq!(streamed, ask_streamed(&serial, None));
    assert_eq!((streamed.content, streamed.reasoning), (want.content, want.reasoning));
    assert_eq!((streamed.finish.as_str(), streamed.completion_tokens, streamed.ids), ("length", 16, want.ids));
}

#[test]
fn streamed_chunks_concatenate_to_the_non_streaming_text_with_and_without_a_stop() {
    let drafted = server(4);
    for stop in [None, Some("o"), Some("C"), Some("E"), Some("CD")] {
        let whole = ask(&drafted, stop);
        let streamed = ask_streamed(&drafted, stop);
        assert_eq!(streamed, whole, "stop {stop:?}");
    }
}
