### Changed

- docs/FEATURE_TESTS.md: a route target set with `"tools": false` was checked once on the served build after its deploy
  (#451). Chats with tools, a small one and an agent-sized one, were answered by D1A. A chat without tools was still
  forwarded. This is a deployment check, not a pre-registered test.
