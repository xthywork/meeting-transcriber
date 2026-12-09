"""切段：切點要落在停頓上、留在 ±TOLERANCE 範圍內，且收尾不留碎片。"""
from meeting_transcriber.audio import plan_cuts


def test_cuts_at_longest_pause_in_range():
    silences = [(560.0, 561.0), (590.0, 593.0), (600.0, 600.6), (640.0, 650.0)]
    cuts = plan_cuts(1000, silences, 570, 630)
    assert cuts == [0.0, 591.5, 1000]


def test_short_recording_is_one_segment():
    assert plan_cuts(500, [], 570, 630) == [0.0, 500]


def test_falls_back_to_quietest_point():
    calls = []

    def quietest(a, b):
        calls.append((a, b))
        return a + 12

    cuts = plan_cuts(1300, [], 570, 630, quietest=quietest, warn=lambda _: None)
    assert cuts == [0.0, 582, 1164, 1300]
    assert calls[0] == (570, 630)
    assert calls[1] == (1152, 1152)        # 剩 718 秒，留不到半段，範圍縮成一點也不能顛倒


def test_hard_cut_without_quietest():
    assert plan_cuts(700, [], 570, 630, warn=lambda _: None) == [0.0, 630, 700]


def test_avoids_tiny_last_segment():
    # 620 秒的停頓比較長，但切在那裡最後一段只剩 280 秒（不到半段），應改選 575 秒
    silences = [(574.0, 576.0), (619.0, 621.5)]
    assert plan_cuts(900, silences, 570, 630) == [0.0, 575.0, 900]
