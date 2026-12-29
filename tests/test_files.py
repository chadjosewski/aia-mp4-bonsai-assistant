import subprocess
import sys

from mp4.files import locked

ADD = """
import sys, time
from pathlib import Path
from mp4.files import locked

path = Path(sys.argv[1])
for _ in range(20):
    with locked(path):
        count = int(path.read_text())
        time.sleep(0.002)
        path.write_text(str(count + 1))
"""


def test_processes_that_lock_a_file_take_turns(tmp_path):
    path = tmp_path / "count.txt"
    path.write_text("0")
    adding = [subprocess.Popen([sys.executable, "-c", ADD, str(path)]) for _ in range(2)]
    assert [p.wait(timeout=60) for p in adding] == [0, 0]
    assert path.read_text() == "40"


def test_a_lock_is_given_up_after_an_error(tmp_path):
    for _ in range(2):
        try:
            with locked(tmp_path / "file"):
                raise KeyError
        except KeyError:
            pass
