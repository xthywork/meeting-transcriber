"""顯示記憶體估算：數字須與 README 的表格一致（RTX 3060 12 GB，總量 11.62 GB）。"""
from types import SimpleNamespace

import pytest

from meeting_transcriber.cli import choose_segment
from meeting_transcriber.config import MODES, TOLERANCE
from meeting_transcriber.memory import FREE_RESERVED_GIB, MemoryModel

# MOSS-Transcribe-Diarize 0.9B 的實際參數（from_model_dir 讀出來的值）
MEM = MemoryModel(weights_gib=1.69, input_tokens_per_second=13.3, kv_bytes_per_token=112 * 1024,
                  context_tokens=131072)
BUDGET_12GB = 11.62      # 12 GB 顯示卡未被其他程式占用時的剩餘空間


def cfg(minutes=None, parallel=None):
    return SimpleNamespace(minutes=minutes, parallel=parallel)


@pytest.mark.parametrize("mode,gib", [("high", 2.94), ("mid", 2.00), ("fast", 1.06)])
def test_per_segment(mode, gib):
    assert MEM.per_segment_gib(MODES[mode] * 60 + TOLERANCE) == pytest.approx(gib, abs=0.01)


def test_auto_on_12gb_picks_high_x3():
    seconds, batch, _ = choose_segment(cfg(), MEM, BUDGET_12GB)
    assert (seconds, batch) == (900, 3)


@pytest.mark.parametrize("parallel,mode", [(1, "high"), (3, "high"), (4, "mid"), (5, "fast"), (8, "fast")])
def test_parallel_picks_longest_mode_that_fits(parallel, mode):
    seconds, batch, _ = choose_segment(cfg(parallel=parallel), MEM, BUDGET_12GB)
    assert (seconds, batch) == (MODES[mode] * 60, parallel)


def test_too_many_parallel_errors():
    with pytest.raises(SystemExit):
        choose_segment(cfg(parallel=9), MEM, BUDGET_12GB)


def test_mode_too_large_for_budget_errors():
    with pytest.raises(SystemExit):
        choose_segment(cfg(minutes=10, parallel=5), MEM, 11.62)


@pytest.mark.parametrize("budget,minutes", [(6.9, 10), (7.0, 15), (4.2, 5)])
def test_below_7gb_starts_from_mid(budget, minutes):
    assert choose_segment(cfg(), MEM, budget)[0] == minutes * 60


def test_no_room_for_one_fast_segment_errors():
    with pytest.raises(SystemExit):
        choose_segment(cfg(), MEM, 3.0)


def test_max_seconds_fits_one_segment():
    s = MEM.max_seconds(4.0)
    assert MEM.batch_size(s, 4.0) == 1 and MEM.batch_size(s + 1, 4.0) == 0


# README「可同時轉錄的段數」表格：-r 為欄、每段分鐘數為列；AUTO 為未指定 -m 時自動選擇的格子
R_COLUMNS = [4, 6, 8, 10, 12, 16, 20, 24, 32]
TABLE = {5: [1, 3, 5, 7, 9, 12, 16, 20, 28], 10: [0, 1, 2, 3, 4, 6, 8, 10, 14], 15: [0, 1, 1, 2, 3, 4, 6, 7, 10]}
AUTO = {4: 5, 6: 10, 8: 15, 10: 15, 12: 15, 16: 15, 20: 15, 24: 15, 32: 15}


@pytest.mark.parametrize("minutes", TABLE)
def test_readme_table(minutes):
    assert [MEM.batch_size(minutes * 60 + TOLERANCE, r) for r in R_COLUMNS] == TABLE[minutes]


@pytest.mark.parametrize("r", R_COLUMNS)
def test_readme_table_auto_choice(r):
    seconds, batch, _ = choose_segment(cfg(), MEM, r)
    assert (seconds, batch) == (AUTO[r] * 60, TABLE[AUTO[r]][R_COLUMNS.index(r)])


def test_free_space_reserves_less():
    # 以剩餘空間估算時 CUDA context 已扣除，只保留 0.3 GB：13.9 GB 在 high 可多容納一段
    assert choose_segment(cfg(), MEM, 13.9)[1] == 3
    assert choose_segment(cfg(), MEM, 13.9, FREE_RESERVED_GIB)[1] == 4
