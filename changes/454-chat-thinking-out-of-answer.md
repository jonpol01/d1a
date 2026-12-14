### Fixed

- Chat: Gemma 4's thought channel (`<|channel>thought ... <channel|>`), which the model sometimes writes with thinking
  off, no longer reaches the answer (#454). It comes back as `reasoning_content`, in a stream as one chunk before the
  tool calls, and a tool call written inside it is not a call.
