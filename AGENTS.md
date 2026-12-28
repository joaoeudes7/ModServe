# Repository Rules

## Architecture: Core/CLI is the source of truth
- Keep shared logic (presets, defaults, auto-select rules, resolution helpers, config handling) in the core/CLI modules (`src/providers/`, `src/cli.py`, `src/engines.py`).
- The TUI (`src/tui/`) must **reuse** that core logic rather than duplicating presets, rules, or state resolution.
- When adding a new Docker image preset or auto-select rule, update `IMAGE_PRESETS` (and `DOCKER_IMAGE_PRESETS`) in `src/providers/__init__.py` only; `src/engines.py` and the TUI consume it from there.
- `MAP.md` shows where things live; update it when a module is added, removed or changes role.
