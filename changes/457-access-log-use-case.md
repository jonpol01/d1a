### Added

- The server's access log ends each System One request's line with the `use_case` it named (#456), so callers behind one
  address can be told apart. A request without one keeps the line it had.
