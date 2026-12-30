### Fixed

- Chat with tools: after a tool's result the model can no longer end its turn before its first token, which gave the
  client an empty answer (#314). No other answer changes.
