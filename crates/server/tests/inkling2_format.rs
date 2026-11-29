//! The Inkling 2 chat format: renders through the pack's own template (goldens built by hand from the template's semantics), the
//! effort levels, the self-framed reply (the model writes its own `<|message_model|>` blocks in special tokens, and the server splits
//! them into reasoning, content and tool calls), the tool-call block, and the format's lookup.
//!
//! The HTTP tests run without a pack: the fixture's `config.json` selects the format, and a byte-level tokenizer carrying the Inkling 2
//! special tokens is assembled from the mock-tokenizer fixture. The engine emits a fixed script of token ids.

mod common;

use common::{http, sse, Opts};
use gb_engine::mock::MockBackend;
use gb_engine::{Backend, Drafter, Engine, EngineConfig, ImageSpan, NoDrafts, PrefillStep, RowOutput, RowRequest, ServeEngine};
use gb_sched::{Admission, CostModel, ModelMemory};
use gb_server::chat_format::{ChatFormat, FormatRegistry};
use gb_server::formats::inkling2::{self, Inkling2Format};
use gb_server::reasoning::{ReasoningCount, ReplySplit};
use gb_server::reasoning_caps::{Source, Verdict};
use gb_server::template::TemplateError;
use gb_server::tokenizer::Tok;
use gb_server::tools::{ToolCall, ToolSchemas};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const TEMPLATE: &str = include_str!("../../../testdata/inkling2/chat_template.jinja");

fn testdata() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/inkling2")
}

fn format() -> Inkling2Format {
    Inkling2Format::new(TEMPLATE).expect("the pack's template parses")
}

fn kwargs(v: Value) -> Map<String, Value> {
    v.as_object().cloned().unwrap()
}

fn render(messages: Value, kw: Value) -> Result<String, TemplateError> {
    format().render(&messages, &kwargs(kw)).map(|r| r.text)
}

const EFFORT_09: &str = "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>";

fn weather_tool() -> Value {
    json!({"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    }})
}

// ---------------------------------------------------------------------------------------------------------------------
// the lookup

#[test]
fn the_format_is_found_by_architecture_model_type_and_id() {
    let r = FormatRegistry::builtin();
    let config: Value = serde_json::from_str(&std::fs::read_to_string(testdata().join("config.json")).unwrap()).unwrap();
    assert_eq!(r.for_config(&config).unwrap().id, "inkling2");
    assert_eq!(r.for_config(&json!({"architectures": ["Inkling2ForConditionalGeneration"]})).unwrap().id, "inkling2");
    assert_eq!(r.for_config(&json!({"model_type": "inkling2"})).unwrap().id, "inkling2");
    // the looped Mini writes the same framing: its architecture and model type resolve to the same format
    let mini: Value =
        serde_json::from_str(&std::fs::read_to_string(testdata().join("../inkling2_loop/config.json")).unwrap()).unwrap();
    assert_eq!(r.for_config(&mini).unwrap().id, "inkling2");
    assert_eq!(r.for_config(&json!({"architectures": ["Inkling2LoopForConditionalGeneration"]})).unwrap().id, "inkling2");
    assert_eq!(r.for_config(&json!({"model_type": "inkling2_loop"})).unwrap().id, "inkling2");
    assert_eq!(
        r.by_id("inkling2").unwrap().names,
        &["Inkling2ForConditionalGeneration", "inkling2", "Inkling2LoopForConditionalGeneration", "inkling2_loop"]
    );
    let f = r.open(&testdata(), None).unwrap();
    assert_eq!(f.id(), "inkling2");
    assert_eq!(f.chat_template().map(|t| t.source()), Some(TEMPLATE));
}

// ---------------------------------------------------------------------------------------------------------------------
// rendering

#[test]
fn a_conversation_with_reasoning_a_tool_call_and_its_result_renders_as_the_template_writes_it() {
    let messages = json!([
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Weather in SF?"},
        {"role": "assistant", "content": null, "reasoning_content": "Need the tool.", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"unit\":\"c\",\"city\":\"SF\"}"}}
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "18C"},
        {"role": "assistant", "content": "It is 18C."},
        {"role": "user", "content": "Thanks"},
    ]);
    let r = format().render(&messages, &kwargs(json!({"tools": [weather_tool()]}))).unwrap();
    let want = concat!(
        "<|message_system|>tool_declare<|content_xml|>",
        r#"[{"description":"Get the weather","name":"get_weather","parameters":{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"},"type":"function"}]"#,
        "<|end_message|>",
        "<|message_system|><|content_text|>You are helpful.<|end_message|>",
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>",
        "<|message_user|><|content_text|>Weather in SF?<|end_message|>",
        "<|message_model|><|content_thinking|>Need the tool.<|end_message|>",
        r#"<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"SF","unit":"c"}}<|end_message|>"#,
        "<|content_model_end_sampling|>",
        "<|message_tool|>get_weather<|content_text|>18C<|end_message|>",
        "<|message_model|><|content_text|>It is 18C.<|end_message|><|content_model_end_sampling|>",
        "<|message_user|><|content_text|>Thanks<|end_message|>",
    );
    assert_eq!(r.text, want);
    // no generation prompt: the model opens its own block
    assert!(!r.starts_in_reasoning);
}

#[test]
fn the_effort_is_the_templates_map_or_a_number_and_an_unknown_one_is_refused() {
    let user = json!([{"role": "user", "content": "hi"}]);
    let tail = "<|message_user|><|content_text|>hi<|end_message|>";
    let effort = |e: &str| format!("<|message_system|><|content_text|>Thinking effort level: {e}<|end_message|>{tail}");
    assert_eq!(render(user.clone(), json!({})).unwrap(), effort("0.9"), "the template's default");
    assert_eq!(render(user.clone(), json!({"reasoning_effort": null})).unwrap(), effort("0.9"));
    for (level, printed) in [
        ("none", "0"),
        ("minimal", "0.1"),
        ("low", "0.2"),
        ("medium", "0.7"),
        ("high", "0.9"),
        ("xhigh", "0.99"),
        ("max", "0.99"),
    ] {
        assert_eq!(render(user.clone(), json!({"reasoning_effort": level})).unwrap(), effort(printed), "{level}");
    }
    assert_eq!(render(user.clone(), json!({"reasoning_effort": 0.5})).unwrap(), effort("0.5"));
    assert_eq!(render(user.clone(), json!({"reasoning_effort": 0})).unwrap(), effort("0"));
    match render(user.clone(), json!({"reasoning_effort": "extreme"})) {
        Err(TemplateError::Raised(m)) => assert_eq!(m, "Unknown reasoning_effort: extreme"),
        other => panic!("an unknown effort must be refused by the template: {other:?}"),
    }
    match render(user, json!({"reasoning_effort": 1.5})) {
        Err(TemplateError::Raised(m)) => assert!(m.contains("[0.0, 0.99]"), "{m}"),
        other => panic!("an effort out of range must be refused: {other:?}"),
    }
}

#[test]
fn the_effort_goes_after_the_leading_system_messages_or_at_the_end() {
    let only_system = json!([{"role": "system", "content": "S"}]);
    assert_eq!(render(only_system, json!({})).unwrap(), format!("<|message_system|><|content_text|>S<|end_message|>{EFFORT_09}"));
}

#[test]
fn an_image_part_renders_as_one_placeholder_and_is_recognised_as_the_template_does() {
    let f = format();
    let messages = json!([{"role": "user", "content": [
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    ]}]);
    assert_eq!(
        f.render(&messages, &Map::new()).unwrap().text,
        format!(
            "{EFFORT_09}<|message_user|><|content_text|>What is this?<|end_message|>\
             <|message_user|><|content_image|><|unused_200054|><|end_message|>"
        )
    );
    for ty in ["image", "input_image", "image_url"] {
        assert!(f.is_image_part(&json!({"type": ty})), "{ty}");
    }
    // a part with no type renders as (empty) text in this template, not as an image
    assert!(!f.is_image_part(&json!({"image_url": {"url": "x"}})));
    assert!(!f.is_image_part(&json!({"type": "text", "text": "x"})));
    assert!(f.serves_images(), "the Inkling 2 tower is served (vision_inkling2)");
}

/// The expansion: each image's one `<|unused_200054|>` becomes `rows x cols` of them right after its `<|content_image|>`, and the span
/// the engine sees starts at the first placeholder; a literal placeholder in text that does not pair with an image is refused.
#[test]
fn each_image_expands_to_rows_times_cols_placeholders_after_its_marker() {
    let f = format();
    let tok = Tok::from_dir(&inkling_mock_dir()).unwrap();
    let messages = json!([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "text", "text": "and"},
        {"type": "image", "image": "data:image/png;base64,AAAA"}
    ]}]);
    let ids = tok.encode(&f.render(&messages, &Map::new()).unwrap().text).unwrap();
    let (pad, marker) = (special("<|unused_200054|>"), special("<|content_image|>"));
    assert_eq!(f.image_placeholder(&tok).unwrap(), (pad, "<|unused_200054|>"));
    // a 333 x 517 image is 13 x 9 cells, a 40 x 40 one is 1
    let counts = [117usize, 1];
    let (out, spans) = f.expand_images(&tok, &ids, &counts).unwrap();
    assert_eq!(spans.iter().map(|s| s.tokens).collect::<Vec<_>>(), counts);
    for (s, &n) in spans.iter().zip(&counts) {
        assert_eq!(out[s.start - 1], marker, "the marker stays a text token right before the run");
        assert!(out[s.start..s.start + n].iter().all(|&t| t == pad));
        assert_ne!(out[s.start + n], pad);
    }
    assert_eq!(out.len(), ids.len() + 116);
    assert!(f.expand_images(&tok, &ids, &[117]).is_err(), "two placeholders, one image");
}

// ---------------------------------------------------------------------------------------------------------------------
// reasoning capabilities

#[test]
fn the_descriptor_offers_the_templates_levels_through_reasoning_effort_and_no_budget() {
    let caps = format().reasoning_capabilities().unwrap();
    assert!(caps.reasons);
    assert_eq!(caps.level_names(), vec!["none", "minimal", "low", "medium", "high", "xhigh", "max"]);
    for l in &caps.levels {
        assert_eq!(l.sets.get("reasoning_effort"), Some(&json!(l.name)), "{}", l.name);
        assert!(!l.thinks, "{}: no prompt opens a block, the model does", l.name);
    }
    let m = caps.markers.as_ref().unwrap();
    assert_eq!((m.open.as_str(), m.close.as_str()), ("<|content_thinking|>", "<|end_message|>"));
    assert!(caps.switch.is_none() && !caps.budget && !caps.template_thinks_by_default);
    assert_eq!(caps.top_level_names(), vec!["reasoning_effort", "max_reasoning_tokens"]);
}

#[test]
fn a_prompt_starts_in_reasoning_only_when_it_ends_inside_a_thinking_block() {
    let f = format();
    assert!(!f.starts_in_reasoning("<|message_user|><|content_text|>hi<|end_message|>"));
    assert!(!f.starts_in_reasoning("<|message_model|>"));
    assert!(f.starts_in_reasoning("<|message_model|><|content_thinking|>"));
    assert_eq!(f.reasoning_close(), "<|end_message|>");
}

// ---------------------------------------------------------------------------------------------------------------------
// the self-framed reply

fn frame(f: &dyn ChatFormat, starts: bool, parts: &[&str]) -> (String, String) {
    let mut sp: Box<dyn ReplySplit> = f.reply_framing(starts).expect("Inkling 2 frames its own reply");
    let (mut r, mut c) = (String::new(), String::new());
    for p in parts {
        let s = sp.push(p);
        r += &s.reasoning;
        c += &s.content;
    }
    let s = sp.finish();
    (r + &s.reasoning, c + &s.content)
}

#[test]
fn thinking_and_text_blocks_split_into_reasoning_and_content_without_their_markers() {
    let f = format();
    let reply = "<|message_model|><|content_thinking|>2 and 2.<|end_message|>\
                 <|message_model|><|content_text|>It is <|end_message|>\
                 <|message_model|><|content_thinking|> Sure.<|end_message|>\
                 <|message_model|><|content_text|>4.<|end_message|><|content_model_end_sampling|>";
    let want = ("2 and 2. Sure.".to_string(), "It is 4.".to_string());
    assert_eq!(frame(&f, false, &[reply]), want);
    // the same whatever the pieces: every cut point, and one character at a time
    for at in (1..reply.len()).filter(|&i| reply.is_char_boundary(i)) {
        assert_eq!(frame(&f, false, &[&reply[..at], &reply[at..]]), want, "cut at {at}");
    }
    let chars: Vec<String> = reply.chars().map(String::from).collect();
    assert_eq!(frame(&f, false, &chars.iter().map(String::as_str).collect::<Vec<_>>()), want);
}

#[test]
fn the_reply_ends_at_end_sampling_or_another_partys_role_token() {
    let f = format();
    for end in ["<|content_model_end_sampling|>", "<|message_user|>", "<|message_system|>", "<|message_tool|>", "<|endoftext|>"] {
        let reply = format!("<|message_model|><|content_text|>done<|end_message|>{end}<|message_model|><|content_text|>more");
        assert_eq!(frame(&f, false, &[&reply]), (String::new(), "done".to_string()), "{end}");
    }
    // end-of-sampling may close a thinking block itself
    assert_eq!(
        frame(&f, false, &["<|message_model|><|content_thinking|>hmm<|content_model_end_sampling|>"]),
        ("hmm".to_string(), String::new())
    );
    // a prompt that ended inside a thinking block: the reply starts as reasoning
    assert_eq!(
        frame(&f, true, &["deep<|end_message|><|message_model|><|content_text|>ok<|end_message|>"]),
        ("deep".to_string(), "ok".to_string())
    );
    // text with no framing at all is content; an author name before a text block is not
    assert_eq!(frame(&f, false, &["plain"]), (String::new(), "plain".to_string()));
    assert_eq!(
        frame(&f, false, &["<|message_model|>assistant<|content_text|>hi<|end_message|>"]),
        (String::new(), "hi".to_string())
    );
}

#[test]
fn a_tool_call_block_is_handed_to_the_tool_splitter_and_parsed() {
    let f = format();
    let reply = concat!(
        "<|message_model|><|content_thinking|>Use the tool.<|end_message|>",
        "<|message_model|>get_weather<|content_invoke_tool_json|>",
        r#"{"name":"get_weather","args":{"city":"SF"}}"#,
        "<|end_message|><|content_model_end_sampling|>"
    );
    let (reasoning, content) = frame(&f, false, &[reply]);
    assert_eq!(reasoning, "Use the tool.");
    assert_eq!(
        content,
        r#"<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"SF"}}<|end_message|>"#
    );
    let schemas = ToolSchemas::from_request(&json!({"tools": [weather_tool()]})).unwrap();
    let mut ts = f.tool_splitter(schemas);
    let mut visible = String::new();
    let mut calls = Vec::new();
    for ch in content.chars() {
        let (v, c) = ts.push(&ch.to_string());
        visible += &v;
        calls.extend(c);
    }
    let (v, c) = ts.finish();
    visible += &v;
    calls.extend(c);
    assert_eq!(visible, "");
    assert_eq!(calls, vec![ToolCall { name: "get_weather".into(), arguments: r#"{"city":"SF"}"#.into() }]);
}

#[test]
fn a_tool_call_parses_only_with_a_matching_name_and_object_args() {
    let s = ToolSchemas::default();
    let p = |b: &str| inkling2::parse_call(b, &s);
    assert_eq!(
        p(r#"get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"SF","days":3}}"#),
        Some(ToolCall { name: "get_weather".into(), arguments: r#"{"city":"SF","days":3}"#.into() })
    );
    // the name may come from the JSON alone (an empty header)
    assert_eq!(
        p(r#"<|content_invoke_tool_json|>{"name":"get_weather","args":{}}"#),
        Some(ToolCall { name: "get_weather".into(), arguments: "{}".into() })
    );
    // the header's name and the JSON's disagree
    assert_eq!(p(r#"get_time<|content_invoke_tool_json|>{"name":"get_weather","args":{}}"#), None);
    // args not an object, or missing
    assert_eq!(p(r#"get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":"city=SF"}"#), None);
    assert_eq!(p(r#"get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":["SF"]}"#), None);
    assert_eq!(p(r#"get_weather<|content_invoke_tool_json|>{"name":"get_weather"}"#), None);
    // not JSON, no name, no marker
    assert_eq!(p(r#"get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"#), None);
    assert_eq!(p(r#"<|content_invoke_tool_json|>{"args":{}}"#), None);
    assert_eq!(p(r#"get_weather{"name":"get_weather","args":{}}"#), None);
}

#[test]
fn a_call_the_parser_refuses_stays_visible_as_written() {
    let f = format();
    let block = r#"<|message_model|>get_time<|content_invoke_tool_json|>{"name":"get_weather","args":{}}<|end_message|>"#;
    let mut ts = f.tool_splitter(ToolSchemas::default());
    let (mut v, c) = ts.push(block);
    assert!(c.is_empty());
    v += &ts.finish().0;
    assert_eq!(v, block);
}

#[test]
fn reasoning_tokens_are_counted_in_every_block_the_reply_opens() {
    const OPEN: u32 = 8;
    const CLOSE: u32 = 10;
    // two thinking blocks of 2 and 1 tokens (each counted through its close), a text block that is not counted
    let reply = [1, OPEN, 5, 6, CLOSE, 1, 4, 7, CLOSE, 1, OPEN, 9, CLOSE, 6];
    for chunk in [1usize, 2, 3, reply.len()] {
        let mut c = ReasoningCount::new(false, Some(CLOSE)).reopening(Some(OPEN));
        for part in reply.chunks(chunk) {
            c.push(part);
        }
        assert_eq!(c.tokens(), 5, "chunk {chunk}");
    }
    // without reopening, a reply that starts outside a thought counts nothing (the other families)
    let mut c = ReasoningCount::new(false, Some(CLOSE));
    c.push(&reply);
    assert_eq!(c.tokens(), 0);
}

// ---------------------------------------------------------------------------------------------------------------------
// through the server

const ENDOFTEXT: u32 = 256; // already in the mock fixture
const SPECIALS: &[&str] = &[
    "<|message_user|>",
    "<|message_model|>",
    "<|message_system|>",
    "<|message_tool|>",
    "<|content_text|>",
    "<|content_image|>",
    "<|content_model_end_sampling|>",
    "<|content_thinking|>",
    "<|end_message|>",
    "<|content_tool_error|>",
    "<|content_xml|>",
    "<|begin_of_text|>",
    "<|content_invoke_tool_json|>",
    "<|content_invoke_tool_text|>",
    "<|unused_200054|>",
];
/// The fixture's ids for [`SPECIALS`]: contiguous after its 256 byte tokens and its 16 added tokens.
const FIRST_SPECIAL: u32 = 272;

fn special(t: &str) -> u32 {
    FIRST_SPECIAL + SPECIALS.iter().position(|s| *s == t).unwrap() as u32
}

/// A model folder whose `config.json` (the pack's) selects the Inkling 2 format, with the pack's template, a byte-level tokenizer that
/// carries the Inkling 2 special tokens (special, as in the pack) and an eos of `<|content_model_end_sampling|>`.
fn inkling_mock_dir() -> PathBuf {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let uniq = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rexl3-inkling2-{}-{uniq}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut tok: Value = serde_json::from_str(&std::fs::read_to_string(fx.join("mock_model/tokenizer.json")).unwrap()).unwrap();
    let added = tok["added_tokens"].as_array_mut().unwrap();
    assert_eq!(added.last().unwrap()["id"], FIRST_SPECIAL - 1, "the mock fixture's added tokens moved");
    for t in SPECIALS {
        added.push(json!({
            "id": special(t), "content": t, "single_word": false, "lstrip": false, "rstrip": false,
            "normalized": false, "special": true
        }));
    }
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_string(&tok).unwrap()).unwrap();
    std::fs::write(
        dir.join("generation_config.json"),
        format!("{{\"eos_token_id\": [{}, {ENDOFTEXT}]}}", special("<|content_model_end_sampling|>")),
    )
    .unwrap();
    for f in ["config.json", "chat_template.jinja"] {
        std::fs::copy(testdata().join(f), dir.join(f)).unwrap();
    }
    dir
}

/// A backend that emits a fixed token script (the generated tokens, in order), then the mock's own tokens.
struct ScriptBackend {
    inner: MockBackend,
    script: Vec<u32>,
    at: usize,
}

impl ScriptBackend {
    fn scripted(&mut self, fallback: RowOutput) -> RowOutput {
        if self.at < self.script.len() {
            let t = self.script[self.at];
            self.at += 1;
            RowOutput { ids: vec![t], values: vec![30.0] }
        } else {
            fallback
        }
    }
}

impl Backend for ScriptBackend {
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        let r = self.inner.prefill(slot, start, tokens, candidates);
        self.scripted(r)
    }
    fn prefill_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> PrefillStep {
        let mut step = self.inner.prefill_slice(slot, prompt, images, done, candidates);
        if let Some(row) = step.row.take() {
            step.row = Some(self.scripted(row));
        }
        step
    }
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        let outs = self.inner.step(reqs, candidates);
        outs.into_iter().map(|rows| rows.into_iter().map(|r| self.scripted(r)).collect()).collect()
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

/// The script of a reply: special-token names and text, in order.
enum Piece<'a> {
    S(&'a str),
    T(&'a str),
}

fn script(tok: &Tok, pieces: &[Piece]) -> Vec<u32> {
    let mut ids = Vec::new();
    for p in pieces {
        match p {
            Piece::S(s) => ids.push(special(s)),
            Piece::T(t) => ids.extend(tok.encode(t).unwrap()),
        }
    }
    ids
}

/// A server on the Inkling 2 fixture whose engine emits the script `pieces` makes.
fn server_emitting(pieces: &[Piece]) -> (common::Server, Vec<u32>) {
    let dir = inkling_mock_dir();
    let tok = Tok::from_dir(&dir).unwrap();
    let ids = script(&tok, pieces);
    let vocab = tok.vocab;
    let s = ids.clone();
    let make = Arc::new(move || {
        let mm = ModelMemory { weights_bytes: 0, kv_bytes_per_token: 1024, state_bytes_per_slot: 1 << 20, activation_reserve: 0 };
        let admission = Admission::new(1u64 << 30, 0, mm, 1).unwrap();
        let backend = ScriptBackend { inner: MockBackend::new(vocab, 1, gb_engine::mock::Fault::None), script: s.clone(), at: 0 };
        let engine = Engine::new(
            backend,
            admission,
            EngineConfig { max_rows: 64, max_drafts: 7, cost: CostModel::from_table(vec![(1, 1.0), (64, 2.0)]), drafting: false },
            Box::new(|| Box::new(NoDrafts) as Box<dyn Drafter>),
        );
        Box::new(engine) as Box<dyn ServeEngine>
    });
    let server = common::start(Opts { max_model_len: 4096, dir: Some(dir), slots: 1, engine: Some(make), ..Default::default() });
    (server, ids)
}

fn body(stream: bool, extra: Value) -> Value {
    let mut b = json!({
        "model": "mock",
        "messages": [{"role": "user", "content": "What is 2+2?"}],
        "max_tokens": 256,
        "temperature": 0.0,
        "stream": stream,
        "stream_options": {"include_usage": true}
    });
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

const THINK_AND_ANSWER: &[Piece] = &[
    Piece::S("<|message_model|>"),
    Piece::S("<|content_thinking|>"),
    Piece::T("Add them."),
    Piece::S("<|end_message|>"),
    Piece::S("<|message_model|>"),
    Piece::S("<|content_text|>"),
    Piece::T("4"),
    Piece::S("<|end_message|>"),
    Piece::S("<|content_model_end_sampling|>"),
    // what a second turn would have written: never generated
    Piece::S("<|message_model|>"),
    Piece::S("<|content_text|>"),
    Piece::T("again"),
];

#[test]
fn the_server_checks_the_descriptor_ok_and_stops_on_the_other_parties_role_tokens() {
    let (s, _) = server_emitting(&[]);
    let sup = &s.state.reasoning_caps;
    assert_eq!((sup.source, sup.verdict), (Source::Declared, Verdict::Ok), "{:?}", sup.findings);
    assert!(sup.unread.is_empty() && sup.undeclared.is_empty() && sup.findings.is_empty(), "{sup:?}");
    assert_eq!((sup.open_id, sup.close_id), (Some(special("<|content_thinking|>")), Some(special("<|end_message|>"))));
    assert!(!sup.caps.budget);
    let stops = gb_server::http::reply_stop_set(&s.state.tok, &*s.state.format);
    let end = special("<|content_model_end_sampling|>");
    assert_eq!(
        stops,
        vec![end, ENDOFTEXT, special("<|message_user|>"), special("<|message_system|>"), special("<|message_tool|>")]
    );
    assert!(!stops.contains(&special("<|message_model|>")), "the model opens its own blocks with it");
}

#[test]
fn a_framed_reply_splits_into_reasoning_and_content_non_streaming_and_streaming() {
    let (s, ids) = server_emitting(THINK_AND_ANSWER);
    let (st, b) = http(s.port, "POST", "/v1/chat/completions", Some(&body(false, json!({}))));
    assert_eq!(st, 200, "{b}");
    let v: Value = serde_json::from_str(&b).unwrap();
    let m = &v["choices"][0]["message"];
    assert_eq!(m["reasoning_content"], "Add them.", "{v}");
    assert_eq!(m["content"], "4", "{v}");
    assert_eq!(v["choices"][0]["finish_reason"], "stop", "{v}");
    let end = ids.iter().position(|&t| t == special("<|content_model_end_sampling|>")).unwrap();
    assert_eq!(v["usage"]["completion_tokens"], end + 1, "the reply ran past end-of-sampling: {v}");
    let think = Tok::from_dir(&inkling_mock_dir()).unwrap().encode("Add them.").unwrap().len();
    assert_eq!(v["usage"]["completion_tokens_details"]["reasoning_tokens"], think + 1, "{v}");

    let (s, _) = server_emitting(THINK_AND_ANSWER);
    let (st, b) = http(s.port, "POST", "/v1/chat/completions", Some(&body(true, json!({}))));
    assert_eq!(st, 200, "{b}");
    let (mut r, mut c) = (String::new(), String::new());
    for ev in sse(&b) {
        let Some(ch) = ev["choices"].get(0) else { continue };
        r += ch["delta"]["reasoning_content"].as_str().unwrap_or_default();
        c += ch["delta"]["content"].as_str().unwrap_or_default();
    }
    assert_eq!((r.as_str(), c.as_str()), ("Add them.", "4"));
}

#[test]
fn a_framed_tool_call_comes_back_as_a_tool_call() {
    let reply = [
        Piece::S("<|message_model|>"),
        Piece::S("<|content_thinking|>"),
        Piece::T("Look it up."),
        Piece::S("<|end_message|>"),
        Piece::S("<|message_model|>"),
        Piece::T("get_weather"),
        Piece::S("<|content_invoke_tool_json|>"),
        Piece::T(r#"{"name":"get_weather","args":{"city":"SF"}}"#),
        Piece::S("<|end_message|>"),
        Piece::S("<|content_model_end_sampling|>"),
    ];
    for stream in [false, true] {
        let (s, _) = server_emitting(&reply);
        let (st, b) = http(s.port, "POST", "/v1/chat/completions", Some(&body(stream, json!({"tools": [weather_tool()]}))));
        assert_eq!(st, 200, "{b}");
        let (reasoning, content, calls, finish) = if stream {
            let (mut r, mut c, mut calls, mut finish) = (String::new(), String::new(), Vec::new(), Value::Null);
            for ev in sse(&b) {
                let Some(ch) = ev["choices"].get(0) else { continue };
                r += ch["delta"]["reasoning_content"].as_str().unwrap_or_default();
                c += ch["delta"]["content"].as_str().unwrap_or_default();
                calls.extend(ch["delta"]["tool_calls"].as_array().cloned().unwrap_or_default());
                if !ch["finish_reason"].is_null() {
                    finish = ch["finish_reason"].clone();
                }
            }
            (r, c, calls, finish)
        } else {
            let v: Value = serde_json::from_str(&b).unwrap();
            let m = &v["choices"][0]["message"];
            (
                m["reasoning_content"].as_str().unwrap_or_default().to_string(),
                m["content"].as_str().unwrap_or_default().to_string(),
                m["tool_calls"].as_array().cloned().unwrap_or_default(),
                v["choices"][0]["finish_reason"].clone(),
            )
        };
        assert_eq!(reasoning, "Look it up.", "stream={stream}: {b}");
        assert_eq!(content, "", "stream={stream}: no framing or call text leaks into the content: {b}");
        assert_eq!(calls.len(), 1, "stream={stream}: {b}");
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(calls[0]["function"]["arguments"], r#"{"city":"SF"}"#);
        assert_eq!(finish, "tool_calls", "stream={stream}: {b}");
    }
}

#[test]
fn a_named_effort_is_accepted_and_an_unknown_one_or_a_budget_is_refused() {
    let (s, _) = server_emitting(THINK_AND_ANSWER);
    let (st, b) = http(s.port, "POST", "/v1/chat/completions", Some(&body(false, json!({"reasoning_effort": "medium"}))));
    assert_eq!(st, 200, "{b}");
    let (st, b) = http(s.port, "POST", "/v1/chat/completions", Some(&body(false, json!({"reasoning_effort": "extreme"}))));
    assert_eq!(st, 400, "{b}");
    assert!(b.contains("none, minimal, low, medium, high, xhigh, max"), "{b}");
    let (st, b) = http(s.port, "POST", "/v1/chat/completions", Some(&body(false, json!({"max_reasoning_tokens": 16}))));
    assert_eq!(st, 400, "no reasoning budget: {b}");
}
