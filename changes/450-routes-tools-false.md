### Added

- Chat routes: `"tools": false` on the large route's target (#450). For a model served without tool calling, which
  refuses any request carrying `tools`: a chat with `tools` (an agent's turn) is answered by D1A instead, with no tier
  pass, `max_tokens` past D1A's limit cut to it. Chats without `tools` still go to the target; the default, `true`,
  forwards them as before.
