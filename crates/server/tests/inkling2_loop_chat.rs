//! The Inkling 2 Mini's chat template through the server's template engine, and the reply markers it writes back through the format.
//!
//! `testdata/inkling2_loop/chat_template.jinja` is the pack's own template; `testdata/inkling2_loop/chat/*.json` are renders of it from
//! Hugging Face's chat-template environment (a Jinja2 reference with its `generation` extension; see that directory's README for how
//! they were made). The `render_*` tests require byte equality, the `parse_*` tests read the assistant turns the goldens contain back
//! into reasoning, content and tool calls through the Mini's format entry.

use gb_server::chat_format::{ChatFormat, FormatRegistry};
use gb_server::formats::inkling2::Inkling2Format;
use gb_server::reasoning::ReplySplit;
use gb_server::template::{ChatTemplate, TemplateError};
use gb_server::tools::{ToolCall, ToolSchemas};
use serde_json::{json, Map, Value};
use std::path::PathBuf;

const TEMPLATE: &str = include_str!("../../../testdata/inkling2_loop/chat_template.jinja");

fn testdata() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/inkling2_loop")
}

fn template() -> ChatTemplate {
    ChatTemplate::new(TEMPLATE).expect("the pack's template opens in the server's template engine")
}

fn format() -> Inkling2Format {
    Inkling2Format::new(TEMPLATE).expect("the pack's template opens in the format")
}

/// Every golden, by case name.
fn goldens() -> Vec<(String, Value)> {
    let dir = testdata().join("chat");
    let mut out: Vec<(String, Value)> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .map(|p| {
            let v: Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
            (v["name"].as_str().unwrap().to_string(), v)
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn golden(name: &str) -> Value {
    goldens().into_iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("no golden named {name}")).1
}

fn kwargs_of(case: &Value) -> Map<String, Value> {
    case["kwargs"].as_object().unwrap().clone()
}

fn rendered_of(name: &str) -> String {
    golden(name)["rendered"].as_str().unwrap_or_else(|| panic!("{name} has no rendering")).to_string()
}

// ---------------------------------------------------------------------------------------------------------------------
// rendering

/// Every case: the engine renders the Python text byte for byte, and fails where Python failed (with the template's own message where
/// it called `raise_exception`).
#[test]
fn render_every_golden_byte_for_byte() {
    let t = template();
    let cases = goldens();
    assert!(cases.len() >= 50, "the corpus shrank to {}", cases.len());
    let (mut failures, mut rendered, mut raised, mut failed) = (Vec::new(), 0, 0, 0);
    for (name, c) in &cases {
        let got = t.render(&c["messages"], true, &kwargs_of(c));
        match (c.get("rendered"), c.get("error")) {
            (Some(Value::String(want)), None) => {
                rendered += 1;
                match got {
                    Ok(g) if g == *want => {}
                    Ok(g) => failures.push(format!("{name}: rendered differently\n--- python\n{want:?}\n--- rust\n{g:?}")),
                    Err(e) => failures.push(format!("{name}: {e}")),
                }
            }
            (None, Some(e)) if e["kind"] == "raised" => {
                raised += 1;
                let want = e["message"].as_str().unwrap();
                match got {
                    Err(TemplateError::Raised(m)) if m == want => {}
                    other => failures.push(format!("{name}: expected the raised error {want:?}, got {other:?}")),
                }
            }
            // a Jinja or Python error in the template body: the wording differs between the engines, the failure must not
            (None, Some(e)) if e["kind"] == "failure" => {
                failed += 1;
                if got.is_ok() {
                    failures.push(format!("{name}: python failed with {:?}, rust rendered {got:?}", e["message"]));
                }
            }
            other => panic!("{name}: malformed golden {other:?}"),
        }
    }
    assert!(failures.is_empty(), "{} of {} cases differ:\n{}", failures.len(), cases.len(), failures.join("\n\n"));
    assert!(
        rendered >= 40 && raised >= 8 && failed >= 1,
        "the corpus lost a kind of case: {rendered} rendered, {raised} raised, {failed} failed"
    );
}

/// The server's own entry point, the format: it first parses a tool call's JSON-text arguments into an object, so every case whose
/// messages already hold objects renders as the template alone does.
#[test]
fn render_every_golden_through_the_format() {
    let f = format();
    let mut checked = 0;
    for (name, c) in goldens() {
        // the one case that is refused by the template alone because its arguments are text: the format parses them (next test)
        if name == "call_arguments_string" {
            continue;
        }
        let got = f.render(&c["messages"], &kwargs_of(&c)).map(|r| r.text);
        match (c.get("rendered"), c.get("error")) {
            (Some(Value::String(want)), None) => assert_eq!(got.as_deref(), Ok(want.as_str()), "{name}"),
            (None, Some(_)) => assert!(got.is_err(), "{name}: expected an error, got {got:?}"),
            other => panic!("{name}: malformed golden {other:?}"),
        }
        checked += 1;
    }
    assert!(checked >= 50);
}

/// OpenAI clients send `arguments` as JSON text: the format turns it into an object before the template sees it, in the text's own key
/// order, and the template then sorts the top level.
#[test]
fn render_json_text_arguments_like_the_parsed_object() {
    let case = golden("tool_call_nested_unordered");
    let mut messages = case["messages"].clone();
    let args = messages[1]["tool_calls"][0]["function"]["arguments"].clone();
    assert!(args.is_object());
    messages[1]["tool_calls"][0]["function"]["arguments"] = Value::String(serde_json::to_string(&args).unwrap());
    let got = format().render(&messages, &kwargs_of(&case)).unwrap().text;
    // serde_json writes its own float text where Python wrote `1e+22`: the text round-trips to the same numbers, so compare after
    // re-reading both call blocks as JSON
    let want = case["rendered"].as_str().unwrap();
    assert_eq!(call_blocks(&got), call_blocks(want));
    // and the template alone refuses the text
    let e = template().render(&messages, true, &kwargs_of(&case)).unwrap_err();
    assert!(matches!(e, TemplateError::Raised(m) if m.contains("must be a parsed object")));
}

/// The call blocks of a rendering, their JSON re-read (key order kept).
fn call_blocks(text: &str) -> Vec<(String, Value)> {
    text.split("<|message_model|>")
        .skip(1)
        .filter_map(|b| b.split_once("<|content_invoke_tool_json|>"))
        .map(|(name, rest)| (name.to_string(), serde_json::from_str(rest.split("<|end_message|>").next().unwrap()).unwrap()))
        .collect()
}

#[test]
fn render_the_effort_is_a_system_turn_before_the_first_other_turn() {
    let t = template();
    let render = |m: Value, kw: Value| t.render(&m, true, kw.as_object().unwrap()).unwrap();
    let eff = |x: &str| format!("<|message_system|><|content_text|>Thinking effort level: {x}<|end_message|>");
    let user = "<|message_user|><|content_text|>hi<|end_message|>";
    assert_eq!(render(json!([{"role": "user", "content": "hi"}]), json!({})), eff("0.9") + user);
    for (level, text) in [
        ("none", "0"),
        ("minimal", "0.1"),
        ("low", "0.2"),
        ("medium", "0.7"),
        ("high", "0.9"),
        ("xhigh", "0.99"),
        ("max", "0.99"),
    ] {
        assert_eq!(
            render(json!([{"role": "user", "content": "hi"}]), json!({"reasoning_effort": level})),
            eff(text) + user,
            "{level}"
        );
    }
    assert_eq!(render(json!([{"role": "user", "content": "hi"}]), json!({"reasoning_effort": 0.5})), eff("0.5") + user);
    let sys = "<|message_system|><|content_text|>s<|end_message|>";
    assert_eq!(
        render(json!([{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]), json!({})),
        format!("{sys}{}{user}", eff("0.9"))
    );
    assert_eq!(render(json!([{"role": "system", "content": "s"}]), json!({})), format!("{sys}{}", eff("0.9")));
    assert_eq!(render(json!([]), json!({"reasoning_effort": "low"})), eff("0.2"));
}

/// Only the top level of a call's arguments is sorted, by code point; nested objects keep their order; the declaration sorts every level.
#[test]
fn render_arguments_sort_the_top_level_only_and_the_declaration_every_level() {
    let t = template();
    let messages = json!([
        {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": {"b": {"z": 1, "a": 2}, "B": 0, "_": 1, "a": [{"y": 1, "x": 2}], "é": 3}}}]}
    ]);
    let tools = json!([{"function": {"name": "f", "parameters": {"z": {"b": 1, "a": 2}, "a": 0}}}]);
    let out = t.render(&messages, true, json!({"tools": tools}).as_object().unwrap()).unwrap();
    assert!(
        out.contains(r#"<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{"B":0,"_":1,"a":[{"y":1,"x":2}],"b":{"z":1,"a":2},"é":3}}<|end_message|>"#),
        "{out}"
    );
    assert!(out.contains(r#"tool_declare<|content_xml|>[{"description":"","name":"f","parameters":{"a":0,"z":{"a":2,"b":1}},"type":"function"}]<|end_message|>"#), "{out}");
    assert!(out.ends_with("<|content_model_end_sampling|>"));
}

/// `{% generation %}` is bookkeeping for the assistant-token mask: the template's assistant turn renders the same inside it, and the
/// other roles outside it are unchanged.
#[test]
fn render_assistant_turns_inside_generation_blocks_are_plain_text() {
    let out = template()
        .render(&json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]), true, &Map::new())
        .unwrap();
    assert_eq!(
        out,
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>q<|end_message|>\
         <|message_model|><|content_text|>a<|end_message|><|content_model_end_sampling|>"
    );
}

/// No tag is silently dropped: one the engine does not implement still fails, by its name, whether it stands alone, wraps a
/// `generation` block, or carries arguments the extension does not take.
#[test]
fn render_an_unsupported_tag_fails_by_name() {
    for (src, name) in [
        ("{% frobnicate %}x", "frobnicate"),
        ("{% generation %}{% frobnicate %}{% endgeneration %}", "frobnicate"),
        ("{% generation x %}a{% endgeneration %}", "generation"),
        ("{% generation_mask %}a{% endgeneration_mask %}", "generation_mask"),
        ("{% trackme %}a{% endtrackme %}", "trackme"),
    ] {
        let e = ChatTemplate::new(src).err().unwrap_or_else(|| panic!("{src:?} opened")).to_string();
        assert!(e.contains(name), "{src:?}: {e}");
        assert!(e.contains("chat:1") || e.contains("unknown statement"), "{src:?}: {e}");
    }
    // the real template with its generation block renamed no longer opens
    let renamed =
        TEMPLATE.replace("{%- generation -%}", "{%- tracked -%}").replace("{%- endgeneration -%}", "{%- endtracked -%}");
    let e = ChatTemplate::new(&renamed).err().expect("a renamed tag must fail").to_string();
    assert!(e.contains("tracked"), "{e}");
    // an unclosed generation block is an error too
    assert!(ChatTemplate::new("{% generation %}a").is_err());
    assert!(ChatTemplate::new("a{% endgeneration %}").is_err());
}

/// The block form of `set`, `dictsort` with `case_sensitive` and per-value `tojson`: each as Python's Jinja2 renders it.
#[test]
fn render_block_set_and_dictsort_as_jinja_does() {
    let t = ChatTemplate::new(
        "{%- set a -%}x{{ 1 + 1 }}{%- endset -%}[{{ a }}]{%- for k, v in d | dictsort(case_sensitive=true) -%}{{ k }}={{ v | tojson }};{%- endfor -%}",
    )
    .unwrap();
    let d = json!({"b": 1, "B": [1, {"y": 1}], "_c": "é", "a": null, "Z": 1.0});
    let out = t.render(&json!([]), true, json!({"d": d}).as_object().unwrap()).unwrap();
    // Python sorts by code point: `B`, `Z`, `_c`, `a`, `b`
    assert_eq!(out, r#"[x2]B=[1, {"y": 1}];Z=1.0;_c="é";a=null;b=1;"#);
}

/// The tag lowering itself: only a `generation` statement is rewritten, never text, comments, raw blocks or strings.
#[test]
fn render_generation_text_in_comments_raw_blocks_and_strings_stays_text() {
    let render = |src: &str| ChatTemplate::new(src).unwrap().render(&json!([]), true, &Map::new()).unwrap();
    assert_eq!(render("{# {% generation %} #}a"), "a");
    assert_eq!(render("{% raw %}{% generation %}{% endraw %}"), "{% generation %}");
    assert_eq!(render(r#"{{ "{% generation %}" }}"#), "{% generation %}");
    assert_eq!(render(r#"{{ "%}" }}{% generation %}b{% endgeneration %}"#), "%}b");
    assert_eq!(render("{% set generation = 'g' %}{{ generation }}"), "g");
    assert_eq!(render("a  {%- generation -%}  b  {%- endgeneration -%}  c"), "abc");
    assert_eq!(render("a\n  {% generation %}\nb\n  {% endgeneration %}\nc"), "a\nb\nc");
    assert_eq!(render("{%generation%}x{%endgeneration%}"), "x");
    assert_eq!(render("{% generation +%}\nx{% endgeneration %}"), "\nx");
    // a body's `set` stays inside, as in the call block the Python extension compiles to
    assert_eq!(render("{% set v = 1 %}{% generation %}{% set v = 2 %}{{ v }}{% endgeneration %}{{ v }}"), "21");
}

// ---------------------------------------------------------------------------------------------------------------------
// the format entry

/// The pack's own folder is selected by its architecture and opens (the first failure of this lane was
/// `chat template failed: syntax error: unknown statement generation`).
#[test]
fn render_the_mini_pack_folder_opens_through_the_registry() {
    let registry = FormatRegistry::builtin();
    let config: Value = serde_json::from_str(&std::fs::read_to_string(testdata().join("config.json")).unwrap()).unwrap();
    assert_eq!(config["architectures"][0], "Inkling2LoopForConditionalGeneration");
    let f = registry.open(&testdata(), None).unwrap_or_else(|e| panic!("the Mini's folder does not open: {e}"));
    assert_eq!(f.id(), "inkling2");
    let want = rendered_of("tools_declared");
    let case = golden("tools_declared");
    assert_eq!(f.render(&case["messages"], &kwargs_of(&case)).unwrap().text, want);
    // no generation prompt: a render never ends inside an open reasoning block
    assert!(!f.render(&json!([{"role": "user", "content": "x"}]), &Map::new()).unwrap().starts_in_reasoning);
}

// ---------------------------------------------------------------------------------------------------------------------
// parse: what the model writes, in the markers the template writes for history

const END_MESSAGE: &str = "<|end_message|>";
const END_SAMPLING: &str = "<|content_model_end_sampling|>";
const MODEL: &str = "<|message_model|>";

/// The last assistant turn of a golden's rendering: the run of `<|message_model|>` blocks before the last `<|content_model_end_sampling|>`,
/// ending with it, which is the text the model itself would have written.
fn assistant_turn(rendered: &str) -> String {
    let end = rendered.rfind(END_SAMPLING).expect("an assistant turn");
    let head = &rendered[..end];
    let mut start = end;
    let mut blocks: Vec<&str> = head.split_inclusive(END_MESSAGE).collect();
    while let Some(b) = blocks.pop() {
        if !b.starts_with(MODEL) {
            break;
        }
        start -= b.len();
    }
    rendered[start..end + END_SAMPLING.len()].to_string()
}

/// A reply through the format: framed, then the tool splitter, fed `piece` characters at a time.
fn parse(f: &dyn ChatFormat, reply: &str, tools: &Value, piece: usize) -> (String, String, Vec<ToolCall>) {
    let schemas = if tools.as_array().is_some_and(|t| t.is_empty()) {
        ToolSchemas::default()
    } else {
        ToolSchemas::from_request(&json!({"tools": tools})).unwrap()
    };
    let mut framing: Box<dyn ReplySplit> = f.reply_framing(false).expect("Inkling 2 frames its own reply");
    let mut splitter = f.tool_splitter(schemas);
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    let mut feed = |text: &str, content: &mut String, calls: &mut Vec<ToolCall>| {
        let (v, c) = splitter.push(text);
        *content += &v;
        calls.extend(c);
    };
    let chars: Vec<char> = reply.chars().collect();
    for chunk in chars.chunks(piece.max(1)) {
        let s = framing.push(&chunk.iter().collect::<String>());
        reasoning.push_str(&s.reasoning);
        feed(&s.content, &mut content, &mut calls);
    }
    let s = framing.finish();
    reasoning.push_str(&s.reasoning);
    feed(&s.content, &mut content, &mut calls);
    let (v, c) = splitter.finish();
    content += &v;
    calls.extend(c);
    (reasoning, content, calls)
}

/// The tools a golden's request declares, or none.
fn tools_of(case: &Value) -> Value {
    case["kwargs"].get("tools").cloned().unwrap_or_else(|| json!([]))
}

/// The tool-calls of an assistant message as the server should hand them back: name and arguments, the arguments read as JSON.
fn expect_calls(message: &Value) -> Vec<(String, Value)> {
    message["tool_calls"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|c| {
                    // a call with no arguments renders as empty ones
                    let args = c["function"]["arguments"].clone();
                    (c["function"]["name"].as_str().unwrap().to_string(), if args.is_null() { json!({}) } else { args })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Each assistant turn the corpus renders, written back by the model, parses into the message it came from.
#[test]
fn parse_every_assistant_turn_of_the_corpus_back_into_its_message() {
    let f = format();
    let mut turns = 0;
    for (name, case) in goldens() {
        let Some(rendered) = case["rendered"].as_str() else { continue };
        let Some(message) = case["messages"].as_array().and_then(|m| m.last()).filter(|m| m["role"] == "assistant") else {
            continue;
        };
        // a marker-like string inside content is the one thing the framing cannot tell from a marker
        if name == "special_text_not_escaped" {
            continue;
        }
        let turn = assistant_turn(rendered);
        let want_reasoning = message["reasoning_content"].as_str().unwrap_or("");
        let want_content = message["content"].as_str().unwrap_or("");
        let want_calls = expect_calls(message);
        for piece in [usize::MAX, 7, 1] {
            let (reasoning, content, calls) = parse(&f, &turn, &tools_of(&case), piece);
            assert_eq!(reasoning, want_reasoning, "{name} (pieces of {piece}): reasoning");
            assert_eq!(content, want_content, "{name} (pieces of {piece}): content");
            assert_eq!(calls.len(), want_calls.len(), "{name} (pieces of {piece}): number of calls {calls:?}");
            for (c, (n, a)) in calls.iter().zip(&want_calls) {
                assert_eq!(&c.name, n, "{name}");
                assert_eq!(&serde_json::from_str::<Value>(&c.arguments).unwrap(), a, "{name}: arguments");
            }
        }
        turns += 1;
    }
    assert!(turns >= 10, "only {turns} assistant turns were checked");
}

/// The arguments keep the order the template wrote: the top level sorted by code point (which no JSON parser would restore from a Value
/// compared as a map), nested objects as given.
#[test]
fn parse_a_call_keeps_the_written_argument_order() {
    let case = golden("tool_call_nested_unordered");
    let turn = assistant_turn(case["rendered"].as_str().unwrap());
    let (_, content, calls) = parse(&format(), &turn, &tools_of(&case), usize::MAX);
    assert_eq!(content, "");
    assert_eq!(calls.len(), 1);
    let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
    let keys: Vec<&String> = args.as_object().unwrap().keys().collect();
    let mut sorted = keys.clone();
    sorted.sort();
    assert_eq!(keys, sorted, "the top level is in code point order");
    assert_eq!(keys.first().map(|k| k.as_str()), Some("Alpha"));
    assert_eq!(keys.last().map(|k| k.as_str()), Some("été"));
    let nested: Vec<&String> = args["Alpha"].as_object().unwrap().keys().collect();
    assert_eq!(nested, ["b", "a", "C"], "nested objects keep their order");
    // the text of the arguments: nested keys are where the template wrote them; the numbers are the same numbers
    assert!(calls[0].arguments.contains(r#""zeta":[3,2,{"y":1,"x":2}]"#), "{}", calls[0].arguments);
    assert_eq!(args["whole"], json!(1.0));
    assert_eq!(args["huge"], json!(1e22));
    assert_eq!(args["big"], json!(12345678901234567890u64));
}

/// The several calls of one turn come back in order, each with its own arguments, and the text before them is the content.
#[test]
fn parse_several_calls_in_one_turn_in_order() {
    let case = golden("tool_calls_several");
    let turn = assistant_turn(case["rendered"].as_str().unwrap());
    let (reasoning, content, calls) = parse(&format(), &turn, &tools_of(&case), 3);
    assert_eq!((reasoning.as_str(), content.as_str()), ("", "Two lookups."));
    let got: Vec<(&str, &str)> = calls.iter().map(|c| (c.name.as_str(), c.arguments.as_str())).collect();
    assert_eq!(
        got,
        [
            ("get_weather", r#"{"city":"Paris"}"#),
            ("search", r#"{"limit":3,"query":"rain"}"#),
            ("get_weather", r#"{"city":"Rome","unit":"f"}"#)
        ]
    );
}

/// Reasoning and answer blocks in any number and order, as the model writes them (`vllm`-style framing of the reference parser is
/// not needed: the markers alone carry the split).
#[test]
fn parse_reasoning_and_text_blocks_interleaved_with_a_tool_call() {
    let f = format();
    let reply = format!(
        "{MODEL}<|content_thinking|>one{END_MESSAGE}{MODEL}<|content_text|>A{END_MESSAGE}{MODEL}<|content_thinking|>two{END_MESSAGE}\
         {MODEL}f<|content_invoke_tool_json|>{{\"name\":\"f\",\"args\":{{\"k\":[1,2]}}}}{END_MESSAGE}{MODEL}<|content_text|>B{END_MESSAGE}{END_SAMPLING}"
    );
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"k": {"type": "array"}}}}}]);
    let (reasoning, content, calls) = parse(&f, &reply, &tools, usize::MAX);
    assert_eq!((reasoning.as_str(), content.as_str()), ("onetwo", "AB"));
    assert_eq!(calls, vec![ToolCall { name: "f".into(), arguments: r#"{"k":[1,2]}"#.into() }]);
}

/// Malformed replies never become a call and never lose text: the block stays visible as written.
#[test]
fn parse_malformed_tool_calls_stay_visible_and_are_never_calls() {
    let f = format();
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
    let block =
        |header: &str, body: &str, close: &str| format!("{MODEL}{header}<|content_invoke_tool_json|>{body}{close}{END_SAMPLING}");
    for (what, reply) in [
        ("truncated JSON", block("f", r#"{"name":"f","args":{"a":"#, END_MESSAGE)),
        ("not JSON", block("f", "f(a=1)", END_MESSAGE)),
        ("header and name disagree", block("g", r#"{"name":"f","args":{}}"#, END_MESSAGE)),
        ("args is text", block("f", r#"{"name":"f","args":"a=1"}"#, END_MESSAGE)),
        ("args is a list", block("f", r#"{"name":"f","args":[1]}"#, END_MESSAGE)),
        ("no args", block("f", r#"{"name":"f"}"#, END_MESSAGE)),
        ("empty name", block("", r#"{"name":"","args":{}}"#, END_MESSAGE)),
        ("never closed", block("f", r#"{"name":"f","args":{"a":1}}"#, "")),
    ] {
        for piece in [usize::MAX, 1] {
            let (reasoning, content, calls) = parse(&f, &reply, &tools, piece);
            if what == "never closed" {
                // the framing closes an open call at the reply's end, so it still parses
                assert_eq!(calls.len(), 1, "{what}: {content:?}");
                continue;
            }
            assert!(calls.is_empty(), "{what} (pieces of {piece}): {calls:?}");
            assert_eq!(reasoning, "", "{what}");
            assert!(content.contains("<|content_invoke_tool_json|>"), "{what}: the block is shown as written: {content:?}");
        }
    }
}

/// A reply that stops inside a thinking block, a reply in other parties' role tokens and text after the end marker.
#[test]
fn parse_stops_where_the_reply_stops() {
    let f = format();
    let none = json!([]);
    // cut inside a thinking block (the token budget ran out): the text so far is reasoning, there is no content
    let (r, c, calls) = parse(&f, &format!("{MODEL}<|content_thinking|>still thinking"), &none, usize::MAX);
    assert_eq!((r.as_str(), c.as_str(), calls.len()), ("still thinking", "", 0));
    // the end marker closes the reply, whatever follows is not read
    let (r, c, _) =
        parse(&f, &format!("{MODEL}<|content_text|>done{END_MESSAGE}{END_SAMPLING}{MODEL}<|content_text|>never"), &none, 1);
    assert_eq!((r.as_str(), c.as_str()), ("", "done"));
    // another party's role token ends it as well
    for role in ["<|message_user|>", "<|message_tool|>", "<|message_system|>"] {
        let (r, c, _) = parse(
            &f,
            &format!("{MODEL}<|content_text|>x{END_MESSAGE}{role}<|content_text|>never{END_MESSAGE}"),
            &none,
            usize::MAX,
        );
        assert_eq!((r.as_str(), c.as_str()), ("", "x"), "{role}");
    }
    // text with no framing is content
    let (r, c, _) = parse(&f, "just text", &none, 2);
    assert_eq!((r.as_str(), c.as_str()), ("", "just text"));
    // an empty reply parses to nothing
    let (r, c, calls) = parse(&f, END_SAMPLING, &none, usize::MAX);
    assert_eq!((r.as_str(), c.as_str(), calls.len()), ("", "", 0));
}

/// The message blocks the template writes for an assistant turn open with the very markers the framing reads: a rendered history turn
/// and the reply that would reproduce it parse to the same pieces whether or not the turn has a name.
#[test]
fn parse_an_author_name_before_a_block_is_not_content() {
    let case = golden("assistant_name");
    let turn = assistant_turn(case["rendered"].as_str().unwrap());
    assert!(turn.starts_with("<|message_model|>agent_a<|content_text|>ok"), "{turn}");
    let (r, c, calls) = parse(&format(), &turn, &json!([]), usize::MAX);
    assert_eq!((r.as_str(), c.as_str(), calls.len()), ("", "ok", 0));
}

// ---------------------------------------------------------------------------------------------------------------------
// the Mini's reasoning levels

/// The Mini declares what the template turns each level into (read back from a render, not retyped) and that no level suppresses its
/// reasoning; the Small's descriptor, from the same format entry, serialises without either field.
#[test]
fn the_minis_levels_carry_the_templates_numbers_and_say_that_none_still_reasons() {
    let caps = Inkling2Format::mini(TEMPLATE).unwrap().reasoning_capabilities().unwrap();
    assert_eq!(caps.level_names(), vec!["none", "minimal", "low", "medium", "high", "xhigh", "max"]);
    let t = template();
    for l in &caps.levels {
        assert!(!l.thinks, "{}: no prompt opens a block", l.name);
        assert_eq!(l.suppresses_reasoning, Some(false), "{}: the model reasons at every level", l.name);
        let rendered = t
            .render(&json!([{"role": "user", "content": "hi"}]), true, json!({"reasoning_effort": l.name}).as_object().unwrap())
            .unwrap();
        let line = rendered.split("Thinking effort level: ").nth(1).unwrap().split("<|end_message|>").next().unwrap();
        assert_eq!(line.parse::<f64>().unwrap(), l.effort.unwrap(), "{}: the template renders {line}", l.name);
    }
    let none = &caps.levels[0];
    assert_eq!((none.name.as_str(), none.effort), ("none", Some(0.0)));
    // the descriptor's JSON says so; the Small's has neither field
    let v = serde_json::to_value(&caps).unwrap();
    assert_eq!(v["levels"][0]["suppresses_reasoning"], json!(false));
    assert_eq!(v["levels"][4]["effort"], json!(0.9));
    let small = Inkling2Format::new(TEMPLATE).unwrap().reasoning_capabilities().unwrap();
    let small = serde_json::to_value(&small).unwrap();
    for l in small["levels"].as_array().unwrap() {
        assert!(l.get("suppresses_reasoning").is_none() && l.get("effort").is_none(), "{l}");
    }
}

/// The format entry picks the descriptor from the pack's config: a folder with the Mini's config gets the Mini's levels, any other the Small's.
#[test]
fn the_format_entry_declares_the_levels_of_the_pack_it_opens() {
    let dir = std::env::temp_dir().join(format!("rexl3-i2-levels-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("chat_template.jinja"), TEMPLATE).unwrap();
    let reg = FormatRegistry::builtin();
    std::fs::write(dir.join("config.json"), r#"{"architectures":["Inkling2LoopForConditionalGeneration"]}"#).unwrap();
    let mini = reg.open(&dir, Some("inkling2")).unwrap().reasoning_capabilities().unwrap();
    assert_eq!(mini.levels[0].suppresses_reasoning, Some(false));
    std::fs::write(dir.join("config.json"), r#"{"architectures":["Inkling2ForConditionalGeneration"]}"#).unwrap();
    let small = reg.open(&dir, Some("inkling2")).unwrap().reasoning_capabilities().unwrap();
    assert_eq!(small.levels[0].suppresses_reasoning, None);
    std::fs::remove_dir_all(&dir).unwrap();
}
