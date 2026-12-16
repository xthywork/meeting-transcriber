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
