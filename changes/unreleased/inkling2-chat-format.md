## New features and improvements

- Added the `inkling2` chat format: replies render through the pack's `chat_template.jinja`, the template's effort levels (none to max) map
  to `reasoning_effort`, and a reply stops at `<|content_model_end_sampling|>` or at another party's role token. The model frames its own
  reply in special tokens (blocks of thinking, text and tool calls in any order), so a format can now split such a reply itself
  (`ChatFormat::reply_framing`); the reasoning tokens are counted in every block the reply opens. Tool calls get a JSON syntax
  (`NAME<|content_invoke_tool_json|>{"name":NAME,"args":{..}}`) whose header name must equal the JSON name. Other formats and
  `/v1/completions` are unchanged.
