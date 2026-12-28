### Changed

- A photo of more than 64 megapixels, a video of more than 4K a frame (4096 x 2304 pixels) and a voice clip of more than
  384,000 samples a second over all channels get a 422 (#461).

### Fixed

- Photos, voice clips and videos are measured before they are decoded, so a file past a limit is refused at once (#461). A
  voice clip past 30 s was decoded completely first.
- WebM videos are answered; they got a 422, since their header holds no frame count (#462).
