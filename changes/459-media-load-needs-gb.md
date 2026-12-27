### Added

- `python -m d1a.serving.media --load-needs-gb N` (#459): while less than N GB of memory is available, a request that would
  load the model gets a 503 at once and nothing is loaded. A loaded model answers as before. Off by default.
