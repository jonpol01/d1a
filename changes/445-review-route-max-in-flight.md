### Added

- The review chat route takes `max_in_flight` from the routes file (#445): a whole number from 1 to 8, default 1. That
  many reviews are forwarded at once; another gets the busy reply at once, never a wait. Unset, one review runs at a
  time, as before.
