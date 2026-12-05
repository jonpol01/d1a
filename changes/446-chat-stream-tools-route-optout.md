### Added

- A chat request may send `x-d1a-route: none` (#446): D1A answers it directly, with no routing pass and no fallback note
  in the reply, and the response carries `x-d1a-route: none`. Other clients are routed as before.

### Changed

- A streamed chat with `tools` streams the text before the first tool call as it is generated (#446), then the tool
  calls in one chunk once the answer is whole. Before, the whole reply arrived at the end.
