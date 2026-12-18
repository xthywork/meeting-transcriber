import sys
from pathlib import Path

import pytest

from meeting_transcriber.cli import build_parser, resolve_output


@pytest.mark.parametrize("argv", [
    ["a.m4a", "o.md", "-m", "fast", "-p", "3"],
    ["-m", "fast", "a.m4a", "-p", "3", "o.md"],
    ["-p", "3", "-m", "fast", "a.m4a", "o.md"],
])
def test_options_in_any_position(argv):
    args = build_parser().parse_intermixed_args(argv)
    assert (args.audio, args.output, args.mode, args.parallel) == (Path("a.m4a"), "o.md", "fast", "3")


def test_r_sets_vram_limit():
    assert build_parser().parse_intermixed_args(["a.m4a", "-r", "10"]).max_vram == "10"


@pytest.mark.parametrize("flag", ["-v", "-V", "--version"])
def test_v_shows_version(flag, capsys):
    with pytest.raises(SystemExit) as e:
        build_parser().parse_intermixed_args([flag])
    assert e.value.code == 0 and capsys.readouterr().out.startswith("mtr ")


def test_output_defaults_to_current_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_output(Path("/elsewhere/會議.m4a"), None) == tmp_path / "會議.md"


def test_output_folder_uses_audio_name(tmp_path):
    assert resolve_output(Path("會議.m4a"), str(tmp_path)) == tmp_path / "會議.md"
    assert resolve_output(Path("會議.m4a"), "missing/") == Path("missing") / "會議.md"


def test_output_file_is_used_as_given():
    assert resolve_output(Path("會議.m4a"), "週會.md") == Path("週會.md")


@pytest.mark.parametrize("flag", ["update", "-update", "--update"])
def test_update_forms(flag, monkeypatch):
    import meeting_transcriber.cli as cli
    called = []
    monkeypatch.setattr(cli, "update", lambda: called.append(flag) or 0)
    monkeypatch.setattr(sys, "argv", ["mtr", flag])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 0 and called == [flag]


def test_help_lists_only_double_dash_update():
    text = build_parser().format_help()
    assert "--update" in text and " -update" not in text


def test_output_accepts_relative_and_absolute_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert resolve_output(Path("會議.m4a"), "~/紀錄/") == tmp_path / "紀錄" / "會議.md"
    assert resolve_output(Path("會議.m4a"), "~/週會.md") == tmp_path / "週會.md"
    assert resolve_output(Path("會議.m4a"), "./紀錄/週會.md") == Path("紀錄/週會.md")
    assert resolve_output(Path("會議.m4a"), "../週會.md") == Path("../週會.md")
    assert resolve_output(Path("會議.m4a"), "/data/週會.md") == Path("/data/週會.md")
