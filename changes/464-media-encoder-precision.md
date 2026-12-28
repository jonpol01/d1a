### Fixed

- Beside an MLX model, the photo and video encoders keep the pixels and the position frequencies in fp32 until
  transformers itself rounds them, so their output is bit-identical to transformers' own (#463). Answers about a photo or a
  video can move slightly.
