"""Load project config and API keys from .env (never commit .env)."""

from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_ENV_PATH = _PROJECT_ROOT / ".env"


def load_env() -> bool:
    """Load .env from project root. Returns True if file existed."""
    return load_dotenv(_ENV_PATH, override=False)
