## New features and improvements

- The server's chat-template engine now opens templates that use Hugging Face's `generation` tag (`{% generation %}...{% endgeneration %}`,
  which renders its body as is), so the Inkling 2 Mini's own template renders: its effort turn, reasoning history, tool declarations,
  tool calls (arguments sorted at the top level, nested objects kept in order), tool results and image parts match Hugging Face's
  Jinja2 environment byte for byte on a 58-case corpus. A template that uses a tag the engine does not implement still fails, naming it.
