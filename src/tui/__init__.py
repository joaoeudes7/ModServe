from __future__ import annotations

import sys


def launch_tui() -> int:
    try:
        import textual  # noqa: F401
    except ImportError:
        print("  TUI requires `textual` (optional extra).")
        print('  Install: pip install -e ".[tui]"')
        print("  Or:      pip install textual")
        return 1

    from .app import ModserveApp

    ModserveApp(splash=True).run()
    return 0


__all__ = ["launch_tui"]

if __name__ == "__main__":
    sys.exit(launch_tui())
