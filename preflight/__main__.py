"""Allow ``python -m preflight`` to invoke the CLI."""
from .cli import main

raise SystemExit(main())
