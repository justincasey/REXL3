//! The Inkling 2 chat format (`Inkling2ForConditionalGeneration`): every message is `ROLE [name] CONTENT_KIND body <|end_message|>` in
//! special tokens, the effort is a system text `Thinking effort level: X`, and there is no generation prompt: the model writes its own
//! `<|message_model|>` blocks — `<|content_thinking|>` reasoning, `<|content_text|>` answers and
//! `NAME<|content_invoke_tool_json|>{"name":NAME,"args":{..}}` tool calls, any number in any order — and stops on
//! `<|content_model_end_sampling|>` (the eos).
//!
//! Every marker is a special token, which `skip_special_tokens` would drop from the text, so the reply is framed by this format
//! ([`ChatFormat::reply_framing`], [`ReplyFraming`]): it is decoded with its special tokens, the framing is read and taken out, thinking
//! blocks become reasoning, text blocks content, and a tool-call block is handed to the tool splitter as
//! `<|message_model|>NAME<|content_invoke_tool_json|>JSON<|end_message|>` ([`TOOL_SYNTAX`]).

use crate::api::{self, ApiError};
use crate::chat_format::{render_normalized, ChatFormat, FormatEntry, RenderedChat};
use crate::reasoning::{ReplySplit, Split};
use crate::reasoning_caps::{AliasTable, EffortLevel, Markers, ReasoningCapabilities};
use crate::template::{ChatTemplate, TemplateError};
use crate::tokenizer::Tok;
use crate::tools::{ToolCall, ToolSchemas, ToolSyntax};
use serde_json::{Map, Value};
use std::path::Path;

/// One format for both Inkling 2 families: the Small (`Inkling2ForConditionalGeneration`) and the looped Mini
/// (`Inkling2LoopForConditionalGeneration`) write the same message framing; each pack's own `chat_template.jinja` is what renders.
pub const ENTRY: FormatEntry = FormatEntry {
    id: "inkling2",
    names: &["Inkling2ForConditionalGeneration", "inkling2", "Inkling2LoopForConditionalGeneration", "inkling2_loop"],
    open,
};

pub const MESSAGE_USER: &str = "<|message_user|>";
pub const MESSAGE_MODEL: &str = "<|message_model|>";
pub const MESSAGE_SYSTEM: &str = "<|message_system|>";
pub const MESSAGE_TOOL: &str = "<|message_tool|>";
pub const CONTENT_TEXT: &str = "<|content_text|>";
pub const CONTENT_IMAGE: &str = "<|content_image|>";
pub const END_SAMPLING: &str = "<|content_model_end_sampling|>";
pub const CONTENT_THINKING: &str = "<|content_thinking|>";
pub const END_MESSAGE: &str = "<|end_message|>";
pub const CONTENT_TOOL_ERROR: &str = "<|content_tool_error|>";
pub const CONTENT_XML: &str = "<|content_xml|>";
pub const CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub const CONTENT_INVOKE_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
const ENDOFTEXT: &str = "<|endoftext|>";
const BEGIN_OF_TEXT: &str = "<|begin_of_text|>";
/// The one token an image part renders as, after `<|content_image|>` (the processor repeats it once per image row).
pub const IMAGE_PAD: &str = "<|unused_200054|>";

/// The template's effort levels (`effort_map`), in its order.
pub const EFFORT_LEVELS: &[&str] = &["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// A tool call as the reply carries it after framing: `<|message_model|>` opens it, `<|end_message|>` closes it, and the block between
/// is `NAME<|content_invoke_tool_json|>{"name":NAME,"args":{..}}`.
pub const TOOL_SYNTAX: ToolSyntax = ToolSyntax { open: MESSAGE_MODEL, close: END_MESSAGE, parse: parse_call };

fn open(dir: &Path) -> Result<Box<dyn ChatFormat>, String> {
    let src = std::fs::read_to_string(dir.join("chat_template.jinja")).map_err(|e| format!("chat_template.jinja: {e}"))?;
    let looped = is_looped_pack(dir);
    let f = if looped { Inkling2Format::mini(&src) } else { Inkling2Format::new(&src) };
    Ok(Box::new(f.map_err(|e| e.to_string())?))
}

/// Whether the pack's `config.json` is the looped Mini's (`Inkling2LoopForConditionalGeneration`): the format then declares the Mini's
/// own reasoning levels. A pack without a readable config is the Small's, as it always was.
fn is_looped_pack(dir: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else { return false };
    let Ok(v) = serde_json::from_str::<Value>(&text) else { return false };
    v.get("architectures").and_then(Value::as_array).is_some_and(|a| a.iter().any(|x| x.as_str() == Some("Inkling2LoopForConditionalGeneration")))
        || v.get("model_type").and_then(Value::as_str) == Some("inkling2_loop")
}

pub struct Inkling2Format {
    template: ChatTemplate,
    looped: bool,
}

impl Inkling2Format {
    /// The Small's format.
    pub fn new(template_source: &str) -> Result<Self, TemplateError> {
        Ok(Self { template: ChatTemplate::new(template_source)?, looped: false })
    }

    /// The Mini's format: the same framing, its own reasoning levels ([`mini_reasoning_capabilities`]).
    pub fn mini(template_source: &str) -> Result<Self, TemplateError> {
        Ok(Self { template: ChatTemplate::new(template_source)?, looped: true })
    }
}

/// The effort is the template's `reasoning_effort` (a level name, default 0.9 when not given); no prompt opens a reasoning block (the model
/// opens its own), so no level `thinks` in the server's sense, there is no switch, and no budget (the engine's budget closes a block the
/// prompt opened).
pub fn reasoning_capabilities() -> ReasoningCapabilities {
    ReasoningCapabilities {
        reasons: true,
        markers: Some(Markers::new(CONTENT_THINKING, END_MESSAGE)),
        switch: None,
        template_thinks_by_default: false,
        variables: Vec::new(),
        levels: EFFORT_LEVELS.iter().map(|l| EffortLevel::new(l, false).sets("reasoning_effort", *l)).collect(),
        budget: false,
        aliases: vec![AliasTable::openai()],
    }
}

/// The template's `effort_map` (its own numbers, in its order): what each level name renders as in `Thinking effort level: X`.
pub const MINI_EFFORT_NUMBERS: [(&str, f64); 7] =
    [("none", 0.0), ("minimal", 0.1), ("low", 0.2), ("medium", 0.7), ("high", 0.9), ("xhigh", 0.99), ("max", 0.99)];

/// The Mini's reasoning levels. The same names, the same `reasoning_effort` variable and the same `thinks: false` as the Small's (no
/// level makes the *prompt* open a block: the model opens its own), now with what the template turns each level into and what the model
/// does: no level suppresses reasoning. The model card warns that `none` "does not fully disable reasoning" and the engine measured it:
/// at `none` the system line reads `Thinking effort level: 0` and the greedy reply still opens `<|content_thinking|>`, as the float64
/// oracle's does on the same rendered prompt (the port spec section 7, a lab record). `none` is
/// short reasoning, not none.
pub fn mini_reasoning_capabilities() -> ReasoningCapabilities {
    let mut c = reasoning_capabilities();
    c.levels = MINI_EFFORT_NUMBERS
        .iter()
        .map(|&(l, n)| EffortLevel::new(l, false).sets("reasoning_effort", l).effort(n, false))
        .collect();
    c
}

/// Read one tool-call block (`NAME<|content_invoke_tool_json|>{"name":NAME,"args":{..}}`): `None` unless the JSON is an object whose
/// `name` is a non-empty string equal to the header's name (an empty header is accepted, the name then comes from the JSON alone) and
/// whose `args` is an object. The arguments are already typed JSON, so the schemas are not consulted.
pub fn parse_call(block: &str, _schemas: &ToolSchemas) -> Option<ToolCall> {
    let (header, body) = block.split_once(CONTENT_INVOKE_TOOL_JSON)?;
    let header = header.trim();
    let call: Value = serde_json::from_str(body.trim()).ok()?;
    let name = call.get("name")?.as_str()?;
    if name.is_empty() || (!header.is_empty() && header != name) {
        return None;
    }
    let args = call.get("args").filter(|a| a.is_object())?;
    Some(ToolCall { name: name.to_string(), arguments: args.to_string() })
}

impl ChatFormat for Inkling2Format {
    fn id(&self) -> &'static str {
        ENTRY.id
    }

    fn render(&self, messages: &Value, kwargs: &Map<String, Value>) -> Result<RenderedChat, TemplateError> {
        let text = render_normalized(&self.template, messages, kwargs)?;
        let starts_in_reasoning = self.starts_in_reasoning(&text);
        Ok(RenderedChat { text, starts_in_reasoning })
    }

    fn render_bounded(
        &self,
        messages: &Value,
        kwargs: &Map<String, Value>,
        max_bytes: usize,
    ) -> Result<RenderedChat, TemplateError> {
        crate::template::with_render_limit(max_bytes, || self.render(messages, kwargs))
    }

    /// The template writes no generation prompt, so a reply begins outside any block: the model opens its own.
    fn starts_in_reasoning(&self, prompt: &str) -> bool {
        prompt.ends_with(CONTENT_THINKING)
    }

    fn reasoning_close(&self) -> &'static str {
        END_MESSAGE
    }

    /// The other parties' role tokens open a turn that is not the model's (`<|message_model|>` is the model's own block opener and never
    /// a stop), and `<|content_model_end_sampling|>` ends the reply whatever `generation_config.json` names.
    fn reply_role_stops(&self, tok: &Tok) -> Vec<u32> {
        [END_SAMPLING, MESSAGE_USER, MESSAGE_SYSTEM, MESSAGE_TOOL].iter().filter_map(|t| tok.token_to_id(t)).collect()
    }

    fn reply_framing(&self, starts_in_reasoning: bool) -> Option<Box<dyn ReplySplit>> {
        Some(Box::new(ReplyFraming::new(starts_in_reasoning)))
    }

    fn reasoning_capabilities(&self) -> Option<ReasoningCapabilities> {
        Some(if self.looped { mini_reasoning_capabilities() } else { reasoning_capabilities() })
    }

    fn chat_template(&self) -> Option<&ChatTemplate> {
        Some(&self.template)
    }

    fn tool_syntax(&self) -> ToolSyntax {
        TOOL_SYNTAX
    }

    fn check_media(&self, messages: &Value, allow_images: bool) -> Result<(), ApiError> {
        api::refuse_media(messages, allow_images)
    }

    /// The template's own test: a part whose `type` is `image`, `input_image` or `image_url` (a part with no `type` renders as text).
    fn is_image_part(&self, part: &Value) -> bool {
        part.get("type").and_then(Value::as_str).is_some_and(|t| matches!(t, "image" | "input_image" | "image_url"))
    }

    fn image_placeholder(&self, tok: &Tok) -> Result<(u32, &'static str), String> {
        let id = tok.token_to_id(IMAGE_PAD).ok_or("the tokenizer has no <|unused_200054|> image placeholder")?;
        Ok((id, IMAGE_PAD))
    }

    /// Rank 0 runs the tower (`vision_inkling2`, `gb_model::families::inkling2::vision`); the image's count comes with its preprocessing
    /// (`rows x cols` 40-pixel cells, no resize), and the expansion repeats the one `<|unused_200054|>` after each `<|content_image|>`
    /// to that count: `200005, 200054 x (rows * cols)`.
    fn serves_images(&self) -> bool {
        true
    }
}

/// Where the reply is, between two markers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum At {
    /// After `<|message_model|>` (and at the start of the reply): the block's author name, until its content kind.
    Header,
    /// Inside a `<|content_thinking|>` block.
    Thinking,
    /// Inside a block shown as content (`<|content_text|>`, and the kinds the model is not expected to write).
    Text,
    /// Inside a `<|content_invoke_tool_json|>` block, handed on to the tool splitter.
    Tool,
    /// After `<|end_message|>`, before the next block.
    Between,
    /// After the end of the reply: nothing more is shown.
    Done,
}

/// The markers a reply may carry (none is a prefix of another).
const MARKERS: &[&str] = &[
    MESSAGE_MODEL,
    CONTENT_THINKING,
    CONTENT_TEXT,
    CONTENT_INVOKE_TOOL_JSON,
    CONTENT_INVOKE_TOOL_TEXT,
    CONTENT_TOOL_ERROR,
    CONTENT_XML,
    CONTENT_IMAGE,
    END_MESSAGE,
    END_SAMPLING,
    MESSAGE_USER,
    MESSAGE_SYSTEM,
    MESSAGE_TOOL,
    ENDOFTEXT,
    BEGIN_OF_TEXT,
];

/// The reply's framing read out of its text (decoded with special tokens): `<|content_thinking|>` blocks are reasoning, `<|content_text|>`
/// blocks (and the other visible kinds) content, a `<|content_invoke_tool_json|>` block goes to the content as a [`TOOL_SYNTAX`] call
/// (so the tool splitter takes it, or shows it as written when the request has no tools), and every marker is taken out. The block
/// header's name is metadata, not content. The reply ends at `<|content_model_end_sampling|>` or another party's role token.
pub struct ReplyFraming {
    at: At,
    header: String,
    pending: String,
}

impl ReplyFraming {
    /// `starts_in_reasoning`: the prompt ended inside an open `<|content_thinking|>`; otherwise the reply starts where a
    /// `<|message_model|>` header would.
    pub fn new(starts_in_reasoning: bool) -> Self {
        Self { at: if starts_in_reasoning { At::Thinking } else { At::Header }, header: String::new(), pending: String::new() }
    }

    fn emit(&mut self, text: &str, out: &mut Split) {
        match self.at {
            At::Header => self.header.push_str(text),
            At::Thinking => out.reasoning.push_str(text),
            At::Text | At::Tool | At::Between => out.content.push_str(text),
            At::Done => {}
        }
    }

    /// Leave the current block: an open tool call is closed (so it still parses), an unfinished header was text after all.
    fn leave(&mut self, out: &mut Split) {
        match self.at {
            At::Tool => out.content.push_str(END_MESSAGE),
            At::Header => out.content.push_str(&std::mem::take(&mut self.header)),
            _ => {}
        }
    }

    fn marker(&mut self, m: &str, out: &mut Split) {
        if self.at == At::Done {
            return;
        }
        match m {
            BEGIN_OF_TEXT => {}
            MESSAGE_MODEL => {
                self.leave(out);
                self.at = At::Header;
            }
            END_MESSAGE => {
                self.leave(out);
                self.at = At::Between;
            }
            END_SAMPLING | MESSAGE_USER | MESSAGE_SYSTEM | MESSAGE_TOOL | ENDOFTEXT => {
                self.leave(out);
                self.at = At::Done;
            }
            kind => {
                // a content kind: the header (the author's name) belongs to the block
                let name = if self.at == At::Header {
                    std::mem::take(&mut self.header)
                } else {
                    self.leave(out);
                    String::new()
                };
                self.at = match kind {
                    CONTENT_THINKING => At::Thinking,
                    CONTENT_INVOKE_TOOL_JSON => {
                        out.content.push_str(MESSAGE_MODEL);
                        out.content.push_str(&name);
                        out.content.push_str(CONTENT_INVOKE_TOOL_JSON);
                        At::Tool
                    }
                    _ => At::Text,
                };
            }
        }
    }
}

/// Where the first marker (or the start of what may still become one, at the end of `s`) is in `s`.
enum Found {
    Marker(usize, &'static str),
    Partial(usize),
    None,
}

fn find_marker(s: &str) -> Found {
    let mut from = 0;
    while let Some(i) = s[from..].find("<|").map(|i| from + i) {
        let rest = &s[i..];
        if let Some(m) = MARKERS.iter().find(|m| rest.starts_with(**m)) {
            return Found::Marker(i, m);
        }
        if MARKERS.iter().any(|m| m.starts_with(rest)) {
            return Found::Partial(i);
        }
        from = i + 2;
    }
    if s.ends_with('<') {
        return Found::Partial(s.len() - 1);
    }
    Found::None
}

impl ReplySplit for ReplyFraming {
    fn push(&mut self, text: &str) -> Split {
        let mut out = Split::default();
        if self.at == At::Done {
            return out;
        }
        self.pending.push_str(text);
        let pending = std::mem::take(&mut self.pending);
        let mut rest = pending.as_str();
        loop {
            match find_marker(rest) {
                Found::Marker(i, m) => {
                    self.emit(&rest[..i], &mut out);
                    self.marker(m, &mut out);
                    rest = &rest[i + m.len()..];
                    if self.at == At::Done {
                        return out;
                    }
                }
                Found::Partial(i) => {
                    self.emit(&rest[..i], &mut out);
                    self.pending = rest[i..].to_string();
                    return out;
                }
                Found::None => {
                    self.emit(rest, &mut out);
                    return out;
                }
            }
        }
    }

    /// What was held back is text after all; an unfinished header is content; an unterminated tool call is left unterminated (the tool
    /// splitter shows it as written).
    fn finish(&mut self) -> Split {
        let mut out = Split::default();
        let rest = std::mem::take(&mut self.pending);
        self.emit(&rest, &mut out);
        if self.at == At::Header {
            out.content.push_str(&std::mem::take(&mut self.header));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(parts: &[&str]) -> (String, String) {
        let mut f = ReplyFraming::new(false);
        let (mut r, mut c) = (String::new(), String::new());
        for p in parts {
            let s = f.push(p);
            r += &s.reasoning;
            c += &s.content;
        }
        let s = f.finish();
        (r + &s.reasoning, c + &s.content)
    }

    #[test]
    fn a_marker_split_across_pieces_is_held_back_and_a_lone_angle_bracket_is_text() {
        let reply = "<|message_model|><|content_thinking|>a<b<|end_message|><|message_model|><|content_text|>x <<|end_message|>";
        let whole = split(&[reply]);
        assert_eq!(whole, ("a<b".to_string(), "x <".to_string()));
        for at in 1..reply.len() {
            assert_eq!(split(&[&reply[..at], &reply[at..]]), whole, "split at {at}");
        }
        let chars: Vec<String> = reply.chars().map(String::from).collect();
        assert_eq!(split(&chars.iter().map(String::as_str).collect::<Vec<_>>()), whole);
    }
}
