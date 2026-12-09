"""切段：切點須落在停頓上、位於 ±TOLERANCE 範圍內，且最後一段不過短。"""
from meeting_transcriber.audio import plan_cuts


def test_cuts_at_longest_pause_in_range():
    silences = [(560.0, 561.0), (590.0, 593.0), (600.0, 600.6), (640.0, 650.0)]
    cuts = plan_cuts(1000, silences, 570, 630, quietest=None)
    assert cuts == [0.0, 591.5, 1000]


def test_short_recording_is_one_segment():
    assert plan_cuts(500, [], 570, 630, quietest=None) == [0.0, 500]


def test_falls_back_to_quietest_point():
    calls = []

    def quietest(a, b):
        calls.append((a, b))
        return a + 12

    cuts = plan_cuts(1300, [], 570, 630, quietest=quietest, warn=lambda _: None)
    assert cuts == [0.0, 582, 1164, 1300]
    assert calls[0] == (570, 630)
    assert calls[1] == (1152, 1152)        # 剩餘 718 秒，無法保留半段；範圍收斂為單一點，起點不得大於終點


def test_avoids_tiny_last_segment():
    # 620 秒的停頓較長，但切在該處時最後一段僅剩 280 秒（不足半段），應改選 575 秒
    silences = [(574.0, 576.0), (619.0, 621.5)]
    assert plan_cuts(900, silences, 570, 630, quietest=None) == [0.0, 575.0, 900]
