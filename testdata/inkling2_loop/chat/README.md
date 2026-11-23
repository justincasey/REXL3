# testdata/inkling2_loop/chat

Goldens for the Inkling 2 Mini's chat template (`../chat_template.jinja`, the pack's own file, byte for byte; sha256
`53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc`, 6,868 bytes, from the pack
`vcruz305/Inkling-2-Mini-SAGE-REXL3-4.23bpw` at revision `44c78c9d229b43dd45e41506071b9f5f939bed44`).

Each `<case>.json` has `name`, `description`, the inputs (`messages`, `kwargs`: `tools`, `reasoning_effort`, ...) and the reference's
output: `rendered`, or `error` (`kind` `raised` with the message when the template called `raise_exception`, `failure` for a Jinja or
Python error in the template body; for `failure` the tests only require that the engine fails too). There are 58 cases: plain, system,
multi-turn and empty conversations; every effort level, numeric efforts and the refused ones; reasoning history; the assistant-turn
prefill; tool declarations (wrapped, bare, sparse, empty); calls with nested and unordered arguments (floats, big integers, `null`,
non-ASCII keys), several calls in one turn, results by id, by name and with neither; image, audio and unknown content parts; empty,
null and missing content; marker-like text; the refused roles, names and argument shapes.

## How they were made

`gen_goldens.py` renders each case with `transformers.utils.chat_template_utils.render_jinja_template`, the function behind
`apply_chat_template` (`add_generation_prompt=True`, as the server renders): Hugging Face's sandboxed Jinja2 environment with
`trim_blocks`, `lstrip_blocks`, the `loopcontrols` extension, the `tojson` override
(`json.dumps(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)`), `raise_exception`, `strftime_now` and the
`generation` extension (a call block: its body renders as is). Every case is also rendered with `return_assistant_tokens_mask=True`
and the two texts must be equal. Versions used: **Jinja2 3.1.6, transformers 5.24.0, tokenizers 0.23.3** (Python 3 from a throwaway
`uv venv`, not committed).

```
uv venv target/chat-ref/.venv
uv pip install --python target/chat-ref/.venv/bin/python jinja2 transformers tokenizers
target/chat-ref/.venv/bin/python testdata/inkling2_loop/chat/gen_goldens.py
```

The corpus never uses a message's `thinking` or `reasoning` key: transformers' render path aliases them onto `reasoning_content`, an API
layer concern the template engine does not share (the generator asserts it).

`crates/server/tests/inkling2_loop_chat.rs` renders every case through the engine's template engine and through the Mini's format entry
and requires byte equality; it also reads the assistant turns of the goldens back through the format's reply parser.
