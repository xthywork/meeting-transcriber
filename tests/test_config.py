import pytest

from meeting_transcriber.config import MODES, parse_mode


@pytest.mark.parametrize("raw", list(MODES))
def test_mode_names(raw):
    assert parse_mode(raw, "-m") == MODES[raw]


def test_minutes():
    assert parse_mode("7", "-m") == 7
    assert parse_mode("2.5", "-m") == 2.5


@pytest.mark.parametrize("raw", ["0", "abc", "-3", "medium"])
def test_invalid(raw):
    with pytest.raises(SystemExit):
        parse_mode(raw, "-m")
