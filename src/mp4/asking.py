"""What the web page, scripts/ingest.py and scripts/serve.py share: the setup that they start from,
and a count of tokens apart from that of the evaluation, with a limit of its own."""

from pathlib import Path

import yaml
from pydantic import ValidationError

from .config import Settings, UsageSettings, load_settings
from .experiment import load_grid
from .llm import UsageMeter


class SettingsError(ValueError):
    """A settings file cannot be used. The message names it and says why, in one line.

    `plain` is what is wrong in words that hold no path, if it can be said so.
    """

    def __init__(self, path: Path, what: str, plain: str | None = None):
        super().__init__(f"{path} {what}")
        self.plain = plain


def default_setup_file(folder: Path) -> Path:
    """The setup that the trials ended with, or the baseline while there is none."""
    final = Path(folder) / "final.yaml"
    return final if final.is_file() else final.with_name("baseline.yaml")


def load_setup(path: Path) -> Settings:
    """The setup in a settings file, or in a grid that describes one and no more."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        is_grid = isinstance(data, dict) and not data.keys().isdisjoint({"base", "vary"})
        setups = load_grid(path) if is_grid else [load_settings(path)]
    except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
        raise _unusable(path, error) from error
    if len(setups) != 1:
        what = f"must describe one setup, but it describes {len(setups)}"
        raise SettingsError(path, what, plain=what)
    return setups[0]


def token_limit(path: Path) -> int:
    """How many input tokens may be sent to paid models, from config/usage.yaml."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return UsageSettings.model_validate(data).max_input_tokens
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise _unusable(path, error) from error


def open_meter(count: Path, limit: Path) -> UsageMeter:
    """The meter that counts in the file `count`, up to the limit that the file `limit` sets."""
    how_to_raise = f"To send more, raise max_input_tokens in {limit}"
    return UsageMeter(count, token_limit(limit), how_to_raise)


def _unusable(path: Path, error: Exception) -> SettingsError:
    if isinstance(error, ValidationError):  # its own text is long and ends in links
        why = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'the file'}: {e['msg']}" for e in error.errors()
        )
    else:
        why = " ".join(str(error).split())
    return SettingsError(path, f"cannot be used: {why}")
