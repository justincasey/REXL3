#!/usr/bin/env python3
"""Regenerate the Inkling 2 Mini chat-template goldens in this directory.

Each `<case>.json` holds the inputs (`messages`, `kwargs`) and what Hugging Face's chat-template environment renders from the pack's own
`../chat_template.jinja`: `rendered` (the text) or `error` (`kind` is `raised` when the template called `raise_exception`, with its
message; `failure` for a Jinja or Python error in the template body, where only "it fails" is compared).

The reference is `transformers.utils.chat_template_utils.render_jinja_template`, the function behind `apply_chat_template`: a sandboxed
Jinja2 environment with `trim_blocks`, `lstrip_blocks`, the `loopcontrols` extension and HF's `generation` extension (its body renders
as is), `tojson` = `json.dumps(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)`, `raise_exception` and
`strftime_now`. Every case is rendered twice, with and without `return_assistant_tokens_mask`, and the two texts must be equal.

Usage (from the engine tree root; the venv is throwaway and git-ignored under target/):
    uv venv target/chat-ref/.venv
    uv pip install --python target/chat-ref/.venv/bin/python jinja2 transformers tokenizers
    target/chat-ref/.venv/bin/python testdata/inkling2_loop/chat/gen_goldens.py
"""
import json
import pathlib
import sys

import jinja2
import tokenizers
import transformers
from transformers.utils.chat_template_utils import render_jinja_template

HERE = pathlib.Path(__file__).resolve().parent
TEMPLATE = (HERE.parent / "chat_template.jinja").read_text(encoding="utf-8")

# keys that transformers' render path aliases onto `reasoning_content`; the corpus must not use them (the engine's template engine does
# no such aliasing, the server's API layer owns it)
ALIASED = ("thinking", "reasoning")


def tool(name, description=None, parameters=None, wrapped=True, type_=None):
    fn = {"name": name}
    if description is not None:
        fn["description"] = description
    if parameters is not None:
        fn["parameters"] = parameters
    if not wrapped:
        if type_:
            fn["type"] = type_
        return fn
    return {"type": type_ or "function", "function": fn}


def call(name, arguments, id_=None):
    c = {"type": "function", "function": {"name": name, "arguments": arguments}}
    if id_ is not None:
        c["id"] = id_
    return c


U = lambda t: {"role": "user", "content": t}
A = lambda t: {"role": "assistant", "content": t}
S = lambda t: {"role": "system", "content": t}

WEATHER = tool(
    "get_weather",
    "Get the weather",
    {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]},
)
SEARCH = tool(
    "search",
    "Search the web",
    {"required": ["query"], "type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 10}}},
)

# out-of-order keys at every level, upper case before `_` before lower case, a non-ASCII key, floats whose Python repr is not JSON's
NESTED_ARGS = {
    "zeta": [3, 2, {"y": 1, "x": 2}],
    "Alpha": {"b": 1, "a": [True, None, "x"], "C": {"z": 0, "A": 1}},
    "mid": 1.5,
    "_u": None,
    "été": "ünï \"quoted\" \\ back\nline\ttab",
    "big": 12345678901234567890,
    "tiny": 1e-07,
    "huge": 1e22,
    "whole": 1.0,
    "neg": -0.0,
    "flag": False,
    "empty_obj": {},
    "empty_list": [],
    "B": "upper",
}

PNG = {"url": "data:image/png;base64,iVBORw0KGgo="}

CASES = []


def case(name, description, messages, **kwargs):
    CASES.append({"name": name, "description": description, "messages": messages, "kwargs": kwargs})


case("plain_user", "one user message", [U("Hello")])
case("system_user", "system then user: the effort goes between them", [S("You are terse."), U("Hi")])
case(
    "multi_turn",
    "user, assistant, user",
    [U("What is 2+2?"), A("4"), U("And 3+3?")],
)
case("system_only", "no non-system message: the effort goes at the end", [S("Only a system prompt.")])
case("empty_messages", "an empty conversation renders the effort alone", [])
case("system_after_user", "a later system message is a plain system turn", [S("a"), U("b"), S("c"), U("d")])

for level in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
    case(f"effort_{level}", f"reasoning_effort named {level}", [U("Think.")], reasoning_effort=level)
case("effort_padded_name", "a level name is trimmed", [U("Think.")], reasoning_effort="  high ")
case("effort_number_half", "a numeric effort prints as Jinja prints the float", [U("Think.")], reasoning_effort=0.5)
case("effort_number_zero_int", "integer 0 is 0.0 and prints 0", [U("Think.")], reasoning_effort=0)
case("effort_number_cap", "0.99 is the largest", [U("Think.")], reasoning_effort=0.99)
case("effort_number_odd", "a long fraction", [U("Think.")], reasoning_effort=0.123456789)
case("effort_null", "null falls back to the default 0.9", [U("Think.")], reasoning_effort=None)
case("effort_unknown_name", "an unknown level is refused", [U("x")], reasoning_effort="extreme")
case("effort_above_range", "1.5 is out of range", [U("x")], reasoning_effort=1.5)
case("effort_below_range", "-0.1 is out of range", [U("x")], reasoning_effort=-0.1)
case("thinking_flag_is_not_read", "enable_thinking and add_generation_prompt change nothing: the template has no such switch", [U("x")], enable_thinking=False)

case(
    "assistant_prefill",
    "a final assistant message is a closed turn (the template has no continue-final-message branch)",
    [U("Write a haiku."), A("Autumn moonlight")],
)
case(
    "assistant_reasoning_history",
    "a past assistant turn re-renders its reasoning_content as a thinking block before its text",
    [U("Why?"), {"role": "assistant", "reasoning_content": "Because physics.", "content": "Physics."}, U("Really?")],
)
case(
    "assistant_reasoning_only",
    "empty content with reasoning renders the thinking block alone",
    [U("Why?"), {"role": "assistant", "reasoning_content": "Hmm.", "content": ""}],
)
case("assistant_empty_content", "empty assistant content with nothing else still renders an empty text block", [U("x"), A("")])
case("assistant_name", "an assistant author name goes after the role token", [U("x"), {"role": "assistant", "name": "agent_a", "content": "ok"}])

case("tools_declared", "two wrapped tools; the declaration sorts keys at every level", [U("Weather in Paris?")], tools=[WEATHER, SEARCH])
case(
    "tools_bare_and_sparse",
    "a tool without the function wrapper, without description or parameters, and with an explicit type",
    [U("x")],
    tools=[tool("noop", wrapped=False), tool("typed", "Typed", {"b": 1, "a": 2}, wrapped=False, type_="custom"), tool("bare", wrapped=True)],
)
case("tools_empty_list", "an empty tools list declares nothing", [U("x")], tools=[])
case(
    "tools_with_system",
    "the declaration comes first, then the system message, then the effort",
    [S("Be brief."), U("Weather?")],
    tools=[WEATHER],
    reasoning_effort="low",
)

case(
    "tool_call_nested_unordered",
    "arguments: only the top level is sorted (case-sensitive), nested objects keep their order",
    [U("go"), {"role": "assistant", "content": "", "tool_calls": [call("search", NESTED_ARGS, "call_1")]}],
    tools=[SEARCH],
)
case(
    "tool_call_with_text",
    "text content before a call renders as its own block",
    [U("go"), {"role": "assistant", "content": "Let me look.", "tool_calls": [call("get_weather", {"unit": "c", "city": "Paris"}, "c1")]}],
    tools=[WEATHER],
)
case(
    "tool_call_with_reasoning",
    "reasoning block, text block, then the call",
    [
        U("go"),
        {
            "role": "assistant",
            "reasoning_content": "Need the weather.",
            "content": "Checking.",
            "tool_calls": [call("get_weather", {"city": "Oslo"})],
        },
    ],
    tools=[WEATHER],
)
case(
    "tool_call_no_arguments",
    "a call without arguments renders empty args",
    [U("go"), {"role": "assistant", "tool_calls": [call("ping", None)]}],
)
case(
    "tool_call_empty_arguments",
    "an empty arguments object renders empty args",
    [U("go"), {"role": "assistant", "content": None, "tool_calls": [call("ping", {})]}],
)
case(
    "tool_calls_several",
    "several calls in one turn, each its own message block",
    [
        U("both"),
        {
            "role": "assistant",
            "content": "Two lookups.",
            "tool_calls": [
                call("get_weather", {"city": "Paris"}, "a"),
                call("search", {"query": "rain", "limit": 3}, "b"),
                call("get_weather", {"city": "Rome", "unit": "f"}, "c"),
            ],
        },
    ],
    tools=[WEATHER, SEARCH],
)
case(
    "tool_results_by_id_and_name",
    "results: header from the call id lookup, from an explicit name, and with neither",
    [
        U("both"),
        {"role": "assistant", "content": "", "tool_calls": [call("get_weather", {"city": "Paris"}, "a"), call("search", {"query": "x"}, "b")]},
        {"role": "tool", "tool_call_id": "a", "content": "18C"},
        {"role": "tool", "tool_call_id": "b", "name": "search", "content": "no hits"},
        {"role": "tool", "content": "orphan"},
        {"role": "tool", "tool_call_id": "zzz", "content": "unknown id"},
        A("Done."),
    ],
    tools=[WEATHER, SEARCH],
)
case(
    "tool_result_parts",
    "a tool result given as content parts: text, a bare string, a part without type, and an image",
    [
        U("img"),
        {"role": "assistant", "tool_calls": [call("search", {"query": "cat"}, "k")]},
        {
            "role": "tool",
            "tool_call_id": "k",
            "content": [{"type": "text", "text": "found"}, "plain", {"text": "no type"}, {"type": "image_url", "image_url": PNG}],
        },
    ],
)

case(
    "image_user",
    "an image part renders one placeholder block; text parts and input_text render as text",
    [{"role": "user", "content": [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": PNG}, {"type": "input_image"}, {"type": "image"}, {"type": "input_text", "text": "end"}]}],
)
case("image_in_assistant", "an image in an assistant message is refused", [{"role": "assistant", "content": [{"type": "image_url", "image_url": PNG}]}])
case("audio_part", "audio is refused", [{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}])
case("unknown_part_type", "an unknown part type is refused by name", [{"role": "user", "content": [{"type": "video_url"}]}])
case("text_part_not_string", "a text part whose text is not a string renders empty", [{"role": "user", "content": [{"type": "text", "text": 5}]}])
case("user_content_empty", "an empty user message", [U("")])
case("user_content_null", "null content renders no block", [{"role": "user", "content": None}, U("next")])
case("user_content_missing", "a message with no content key renders no block", [{"role": "user"}, U("next")])
case("user_content_empty_parts", "an empty parts list renders no block", [{"role": "user", "content": []}, U("next")])

case("special_text_not_escaped", "marker-like text in content is passed through verbatim", [U("a <|end_message|> b <|message_user|> c {{ x }} {% y %}")])
case("whitespace_kept", "leading, trailing and inner whitespace of content is kept", [U("  lead\n\n  trail  \n"), A("\t tab")])
case("unicode_content", "non-ASCII text is not escaped", [U("héllo wörld 日本語 🎉")])
case("unknown_role", "an unknown role is refused by name", [{"role": "developer", "content": "x"}])
case("assistant_name_mismatch", "an assistant name that differs from its call is refused", [{"role": "assistant", "name": "a", "content": "", "tool_calls": [call("b", {})]}])
case("call_arguments_string", "a JSON-string arguments value is refused (the server parses it before rendering)", [{"role": "assistant", "tool_calls": [call("f", '{"a": 1}')]}])
case("call_arguments_list", "arguments that are not an object are refused", [{"role": "assistant", "tool_calls": [call("f", [1, 2])]}])
case("call_name_not_string", "a call whose function name is not a string is refused", [{"role": "assistant", "tool_calls": [call(7, {})]}])
case("call_without_function", "a call with no function key fails in the template body", [{"role": "assistant", "tool_calls": [{"id": "x"}]}])


def render(messages, kwargs, mask):
    kw = dict(kwargs)
    tools = kw.pop("tools", None)
    out, _ = render_jinja_template(
        [messages], tools=tools, chat_template=TEMPLATE, add_generation_prompt=True, return_assistant_tokens_mask=mask, **kw
    )
    return out[0]


def main():
    for old in HERE.glob("*.json"):
        old.unlink()
    names = set()
    for c in CASES:
        assert c["name"] not in names, c["name"]
        names.add(c["name"])
        assert not any(k in m for m in c["messages"] for k in ALIASED), c["name"]
        entry = dict(c)
        try:
            a = render(c["messages"], c["kwargs"], False)
            b = render(c["messages"], c["kwargs"], True)
            assert a == b, f"{c['name']}: the generation tracker changed the text"
            entry["rendered"] = a
        except jinja2.exceptions.TemplateError as e:
            # raise_exception raises exactly `jinja2.exceptions.TemplateError`; every other Jinja failure is a subclass
            kind = "raised" if type(e) is jinja2.exceptions.TemplateError else "failure"
            entry["error"] = {"kind": kind, "message": str(e)}
        except Exception as e:  # a Python error in the template body (a type error on an unexpected value)
            entry["error"] = {"kind": "failure", "message": f"{type(e).__name__}: {e}"}
        (HERE / f"{c['name']}.json").write_text(json.dumps(entry, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(CASES)} cases; jinja2 {jinja2.__version__}, transformers {transformers.__version__}, tokenizers {tokenizers.__version__}", file=sys.stderr)


if __name__ == "__main__":
    main()
