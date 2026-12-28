### Changed

- A PNG or WebP photo of more than 64 megapixels, and a JPEG of more than 110, get a 422 (#461). A JPEG between the two,
  such as a phone's 108-megapixel photo, is read at half its width and height, which takes about 300 MB of memory instead
  of 1.2 GB.
- A video of more than 4K a frame (4096 x 2304 pixels), 8K for example, gets a 422 (#461).
- A voice clip of more than 384,000 samples a second over all channels gets a 422 (#461).

### Fixed

- Photos, voice clips and videos are measured before they are decoded, so a file past a limit is refused at once (#461). A
  voice clip past 30 s was decoded completely first.
- WebM videos are answered; they got a 422, since their header holds no frame count (#462).
