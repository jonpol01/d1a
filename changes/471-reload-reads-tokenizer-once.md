### Fixed

- `--idle-unload`: a server that unloads and loads its model again and again no longer grows on macOS (#470). Each reload read
  the tokenizer again and left about 0.4 GB in the process. The tokenizer, and the processor of the photo and voice encoders,
  are now read once and stay in memory, which also makes a reload about 1 s faster.
