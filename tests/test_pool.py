"""One worker pool serves every file of a run, and each file may name its own lines."""

import sys
import threading
from pathlib import Path

import mutator.cli
from mutator.cli import parse_args, run
from mutator.runner import CommandResult

ONE_SITE = "def one():\n    return 1\n"
FIVE_SITES = (
    "def five(x):\n"
    "    if x > 0:\n"
    "        return x + 1\n"
    "    return 0\n"
)


def _source(root: Path, name: str, text: str) -> None:
    path = root / "src" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8")


class MeetingRunner:
    """Kills a mutant only when another mutant's run is in progress at the same time.

    The baseline, which runs in the project root, passes at once. A mutant runs in a worker
    overlay and waits for a second mutant to arrive; without one it gives up and passes,
    so the mutant survives.
    """

    meeting = threading.Barrier(2, timeout=10)

    def __init__(self, verbose=False):
        self.verbose = verbose

    def run(self, command, cwd, timeout):
        if "mutation-workers" not in Path(cwd).parts:
            return CommandResult(code=0, timed_out=False, seconds=0.01, output="")
        try:
            type(self).meeting.wait()
        except threading.BrokenBarrierError:
            return CommandResult(code=0, timed_out=False, seconds=0.01, output="")
        return CommandResult(code=1, timed_out=False, seconds=0.01, output="")


def test_mutants_of_different_files_run_at_the_same_time(tmp_path, monkeypatch, capsys):
    _source(tmp_path, "a.py", ONE_SITE)
    _source(tmp_path, "b.py", ONE_SITE)
    MeetingRunner.meeting = threading.Barrier(2, timeout=10)
    monkeypatch.setattr(mutator.cli, "CommandRunner", MeetingRunner)

    code = run(
        [
            "--no-coverage",
            "--mutate-all",
            "--max-workers",
            "2",
            "--root",
            str(tmp_path),
            "--test-command",
            "fake",
            "src/a.py",
            "src/b.py",
        ]
    )

    out = capsys.readouterr().out
    assert code == 0, out
    assert "KILLED    src/a.py:2 1 -> 0" in out
    assert "KILLED    src/b.py:2 1 -> 0" in out
    assert not (tmp_path / "target" / "mutation-workers").exists() or not any(
        (tmp_path / "target" / "mutation-workers").iterdir()
    )


def test_file_lines_parse_per_path_and_keep_lines_as_the_default():
    options = parse_args(
        ["--lines", "4", "--file-lines", "src/a.py=2, 3", "--file-lines", "src/b.py=4", "src"]
    )
    assert options.lines == {4}
    assert options.file_lines == {"src/a.py": {2, 3}, "src/b.py": {4}}


def test_file_lines_reject_an_entry_without_lines():
    assert parse_args(["--file-lines", "src/a.py", "src"]).exit_code == 1
    assert parse_args(["--file-lines", "src/a.py=", "src"]).exit_code == 1


def test_a_scan_limits_only_the_file_its_lines_name(tmp_path, capsys):
    _source(tmp_path, "a.py", FIVE_SITES)
    _source(tmp_path, "b.py", FIVE_SITES)

    code = run(
        [
            "--scan",
            "--no-coverage",
            "--root",
            str(tmp_path),
            "--file-lines",
            "src/a.py=3",
            "src/a.py",
            "src/b.py",
        ]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "Scan: 2 mutation sites in src/a.py" in out
    assert "Scan: 5 mutation sites in src/b.py" in out


class LineRunner:
    """Kills every mutant, so the log names each one that ran."""

    def __init__(self, verbose=False):
        self.verbose = verbose

    def run(self, command, cwd, timeout):
        code = 1 if "mutation-workers" in Path(cwd).parts else 0
        return CommandResult(code=code, timed_out=False, seconds=0.01, output="")


def test_a_run_mutates_only_the_lines_each_file_names(tmp_path, monkeypatch, capsys):
    _source(tmp_path, "a.py", FIVE_SITES)
    _source(tmp_path, "b.py", FIVE_SITES)
    monkeypatch.setattr(mutator.cli, "CommandRunner", LineRunner)

    code = run(
        [
            "--no-coverage",
            "--mutate-all",
            "--root",
            str(tmp_path),
            "--test-command",
            "fake",
            "--lines",
            "4",
            "--file-lines",
            "src/a.py=3",
            "src/a.py",
            "src/b.py",
        ]
    )

    killed = sorted(
        line.split()[1] for line in capsys.readouterr().out.splitlines() if line.startswith("KILLED")
    )
    assert code == 0
    assert killed == ["src/a.py:3", "src/a.py:3", "src/b.py:4"]


def test_file_lines_must_name_a_file_the_run_mutates(tmp_path, capsys):
    _source(tmp_path, "a.py", FIVE_SITES)

    code = run(
        [
            "--scan",
            "--no-coverage",
            "--root",
            str(tmp_path),
            "--file-lines",
            "src/missing.py=3",
            "src/a.py",
        ]
    )

    assert code == 1
    assert "src/missing.py" in capsys.readouterr().err


def test_one_worker_moves_to_each_files_own_overlay(tmp_path, capsys):
    _source(tmp_path, "a.py", ONE_SITE)
    _source(tmp_path, "b.py", ONE_SITE)
    originals = {name: (tmp_path / "src" / name).read_bytes() for name in ("a.py", "b.py")}
    # A mutant is killed only through the worker's private copy of its file: one written
    # through a link to the project's own file would survive.
    (tmp_path / "check.py").write_text(
        "import os, sys\n"
        "sys.path.insert(0, 'src')\n"
        "import a, b\n"
        "private = lambda name: not os.path.islink(os.path.join('src', name))\n"
        "wrong = (a.one() != 1 and private('a.py')) or (b.one() != 1 and private('b.py'))\n"
        "raise SystemExit(1 if wrong else 0)\n",
        encoding="utf-8",
    )
    command = f"{sys.executable} check.py"

    code = run(
        [
            "--no-coverage",
            "--mutate-all",
            "--max-workers",
            "1",
            "--root",
            str(tmp_path),
            "--test-command",
            command,
            "src/a.py",
            "src/b.py",
        ]
    )

    out = capsys.readouterr().out
    assert code == 0, out
    assert "KILLED    src/a.py:2 1 -> 0" in out
    assert "KILLED    src/b.py:2 1 -> 0" in out
    for name, original in originals.items():
        assert (tmp_path / "src" / name).read_bytes() == original
