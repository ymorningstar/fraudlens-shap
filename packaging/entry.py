"""PyInstaller entry point for the standalone fraudlens executable."""

from fraudlens.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
