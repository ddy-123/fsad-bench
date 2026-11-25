"""Allow `python -m fsad ...` without installing the package."""

from fsad.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
