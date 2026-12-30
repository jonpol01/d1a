### Fixed

- Chat with tools: an assistant message with both text and a tool call no longer makes the next answer empty (#466).
  Gemma 4's chat template wrote the text after the tool's result and closed the turn there; it now goes in front of the
  call. The prompt of a call without text is unchanged.
