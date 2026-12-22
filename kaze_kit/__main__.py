"""Allow running `python3 -m kaze_kit ...` directly."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
