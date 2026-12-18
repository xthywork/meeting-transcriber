import subprocess

import pytest

import meeting_transcriber.update as upd


def _git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                   check=True, capture_output=True)


@pytest.fixture
def repos(tmp_path, monkeypatch):
    """remote（bare）與從它 clone 的專案資料夾。"""
    remote, work = tmp_path / "remote.git", tmp_path / "work"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    subprocess.run(["git", "clone", "-q", str(remote), str(work)], check=True, capture_output=True)
    (work / "pyproject.toml").write_text('[project]\nversion = "1.0.0"\n')
    _git(work, "add", "-A")
    _git(work, "commit", "-qm", "init")
    _git(work, "push", "-q", "-u", "origin", "main")
    monkeypatch.setattr(upd, "PROJECT_DIR", work)
    monkeypatch.setattr(upd, "__version__", "1.0.0")
    return remote, work


def test_up_to_date(repos, capsys):
    assert upd.update() == 0
    assert "已是最新版本（mtr 1.0.0）" in capsys.readouterr().err


def test_branch_without_upstream_explains(repos):
    _, work = repos
    _git(work, "switch", "-q", "-c", "polish")
    with pytest.raises(SystemExit) as e:
        upd.update()
    assert "目前在 polish 分支，沒有對應的遠端分支" in str(e.value)
