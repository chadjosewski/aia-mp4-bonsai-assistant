"""The setup and the count of tokens that the page, ingest.py and serve.py share."""

import subprocess

import pytest
import yaml
from test_experiment import BASE, GRID, ROOT, grid_file, script

from mp4.asking import SettingsError, default_setup_file, load_setup, open_meter, token_limit
from mp4.experiment import load_grid
from mp4.llm import CapReached

CONFIG = ROOT / "config"


# --- The setup


def test_a_settings_file_and_a_grid_of_one_are_both_a_setup():
    assert load_setup(CONFIG / "baseline.yaml") == BASE
    assert [load_setup(CONFIG / "final.yaml")] == load_grid(CONFIG / "final.yaml")


def test_the_default_is_the_final_setup_and_else_the_baseline(tmp_path):
    assert default_setup_file(tmp_path) == tmp_path / "baseline.yaml"
    (tmp_path / "final.yaml").touch()
    assert default_setup_file(tmp_path) == tmp_path / "final.yaml"


def test_the_scripts_start_from_the_default_of_the_page():
    for name in ("ingest", "serve"):
        assert script(name).DEFAULT_CONFIG == default_setup_file(CONFIG) == CONFIG / "final.yaml"


def test_a_grid_of_several_setups_is_refused_with_their_number(tmp_path):
    with pytest.raises(SettingsError, match=r"grid\.yaml must describe one setup.* 15$") as error:
        load_setup(GRID)
    assert "one setup" in error.value.plain and str(GRID.parent) not in error.value.plain
    with pytest.raises(SettingsError, match="one setup.* 0$"):
        load_setup(grid_file(tmp_path, retriever__kind=[]))


WRONG = {
    "empty": "",
    "a list": "[1, 2]",
    "a word": "chunker",
    "not YAML": "chunker: [",
    "a tab": "chunker:\n\tkind: fixed",
    "another key": "colour: red",
    "a wrong value": "chunker: {kind: other}",
    "no such date": "chunker: 2026-13-45",
    "a grid without setups": "base: baseline.yaml",
    "a grid on no file": "{base: nowhere.yaml, vary: {}}",
    "a grid on a folder": "{base: ., vary: {}}",
    "a grid on a number": "{base: 3, vary: {}}",
    "a grid of no section": "{base: baseline.yaml, vary: {colour.shade: [red]}}",
    "a grid of a value": "{base: baseline.yaml, vary: {top_k: [3]}}",
    "a grid of no list": "{base: baseline.yaml, vary: {retriever.kind: bm25}}",
    "a grid with a number for a key": "{base: baseline.yaml, vary: {3: [3]}}",
}


@pytest.mark.parametrize("text", WRONG.values(), ids=WRONG.keys())
def test_a_wrong_file_is_named_in_one_line(tmp_path, text):
    path = tmp_path / "mine.yaml"
    (tmp_path / "baseline.yaml").write_bytes((CONFIG / "baseline.yaml").read_bytes())
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SettingsError) as error:
        load_setup(path)
    assert "mine.yaml cannot be used: " in str(error.value) and "\n" not in str(error.value)
    assert "pydantic" not in str(error.value) and error.value.plain is None


@pytest.mark.parametrize("what", ["missing", "a folder", "bytes"])
def test_a_file_that_cannot_be_read_is_named(tmp_path, what):
    path = tmp_path / "mine.yaml"
    if what == "a folder":
        path.mkdir()
    elif what == "bytes":
        path.write_bytes(b"\xff\xfe\x00\xd8")
    with pytest.raises(SettingsError, match=r"mine\.yaml cannot be used"):
        load_setup(path)


# --- The count of tokens


def limit_file(tmp_path, limit) -> object:
    path = tmp_path / "usage.yaml"
    path.write_text(yaml.safe_dump({"max_input_tokens": limit}), encoding="utf-8")
    return path


def test_the_meter_stops_at_the_limit_in_the_file_and_says_how_to_raise_it(tmp_path):
    count, limit = tmp_path / "local" / "usage.json", limit_file(tmp_path, 100)
    meter = open_meter(count, limit)
    assert meter.max_input_tokens == 100
    meter.record(90, 5)
    with pytest.raises(CapReached) as refused, open_meter(count, limit).reserve(11):
        pass
    said = str(refused.value)
    assert "90 of 100" in said and str(count) in said
    assert "max_input_tokens" in said and str(limit) in said
    limit_file(tmp_path, 200)
    with open_meter(count, limit).reserve(11):
        pass


@pytest.mark.parametrize("limit", [-1, "many", None, 1.5])
def test_a_wrong_limit_is_refused_and_not_ignored(tmp_path, limit):
    with pytest.raises(SettingsError, match=r"usage\.yaml cannot be used: max_input_tokens"):
        token_limit(limit_file(tmp_path, limit))
    with pytest.raises(SettingsError, match=r"none\.yaml"):
        token_limit(tmp_path / "none.yaml")


def test_the_kept_limit_is_far_below_that_of_the_evaluation():
    assert token_limit(CONFIG / "usage.yaml") == 1_000_000


def test_git_ignores_the_count_but_keeps_that_of_the_evaluation():
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    count = script("serve").USAGE_FILE

    def ignored(path) -> bool:
        command = ["git", "-C", str(ROOT), "check-ignore", "-q", "--no-index", str(path)]
        return subprocess.run(command, check=False).returncode == 0

    assert ignored(count) and ignored(count.with_name(f"{count.name}.lock"))
    assert script("evaluate").USAGE_FILE != count
    assert not ignored(script("evaluate").USAGE_FILE)
