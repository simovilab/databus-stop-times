# stoptimes-studio

One API behind the web UI (`web/`) and the terminal UI for data, training, models and
validation. Design: `docs/UI_DESIGN.md`.

```
stoptimes studio api    # REST + WebSocket API (binds to 127.0.0.1 by default)
stoptimes studio tui    # terminal UI
```

Nothing may depend on this package. It composes the others, like `stoptimes` (the CLI).
