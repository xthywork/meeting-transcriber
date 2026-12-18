"""failure_reason：判斷模型是否卡住而需要重新轉錄。"""
import time

import pytest

from meeting_transcriber.transcriber import REPEAT_LIMIT, failure_reason


def utt(text, start=0, end=5, speaker="S01"):
    return f"[{start}][{speaker}]{text}[{end}]"


def failed(text, hit_limit=False):
    return failure_reason(text, hit_limit) is not None


@pytest.mark.parametrize("text", [
    utt("正常的發言內容"),
    utt("對" * 9),
    utt("對" * 10),                          # 實際連說 10 次，曾被誤判
    utt("對" * (REPEAT_LIMIT - 1)),
    utt("真的" * (REPEAT_LIMIT - 1)),
    utt("對" * 15 + "好" + "對" * 15),
    utt("，" * 100),                          # 標點不算重複單元
    "",
])
def test_not_failed(text):
    assert not failed(text)


@pytest.mark.parametrize("text", [
    utt("對" * REPEAT_LIMIT),
    utt("對" * 1000),
    utt("真的" * REPEAT_LIMIT),
    utt("我覺得" * REPEAT_LIMIT),
    utt("就是這樣" * REPEAT_LIMIT),
])
def test_repeat_failed(text):
    assert failed(text)


@pytest.mark.parametrize("sep", ["，", ",", " ", "、", "。", "！", "？"])
def test_repeat_with_separators(sep):
    assert failed(utt(sep.join(["對"] * REPEAT_LIMIT)))


def test_mixed_separators():
    assert failed(utt("對，對、對。 " * 10))


def test_reason_names_repeated_word():
    assert "「對」" in failure_reason(utt("對" * REPEAT_LIMIT), False)


@pytest.mark.parametrize("text", [
    utt("對" * 15) + utt("對" * 15, 5, 10, "S02"),       # 不同說話人不累加
    utt("對" * 15) + utt("對" * 15, 5, 10),              # 同一說話人的不同句也不累加
    utt("對" * 10) + utt("後面繼續正常發言", 5, 10),
    "".join(utt("對" * 10, i, i + 1) for i in range(20)),
    utt("正常") + "[5][S02]" + "對" * 10,
    utt("對" * 15) + "[5][S01]" + "對" * 15,
    "[0][S01]" + "對" * (REPEAT_LIMIT - 1),
])
def test_boundaries_not_failed(text):
    assert not failed(text)


@pytest.mark.parametrize("text", [
    utt("正常") + utt("對" * REPEAT_LIMIT, 5, 10) + utt("後續正常", 10, 15),
    "[0][S01]" + "對" * REPEAT_LIMIT,                    # 最後一句沒有結束時間戳
    utt("正常") + "[5][S02]" + "對" * REPEAT_LIMIT,
    utt("正常") + "對" * REPEAT_LIMIT,                   # 沒有任何標記的尾端
    "對" * REPEAT_LIMIT,
])
def test_boundaries_failed(text):
    assert failed(text)


@pytest.mark.parametrize("text", ["", utt("正常內容"), utt("對" * 10), utt("對" * REPEAT_LIMIT),
                                  "[0][S01]" + "對" * 1000])
def test_hit_limit_first(text):
    assert failure_reason(text, True) == "輸出用完上限（可能卡住）"


@pytest.mark.parametrize("text", [utt("對" * 20000), utt("，" * 20000), utt("正常發言內容" * 3000),
                                  utt("對" + "，" * 20000)])
def test_long_output_is_fast(text):
    t = time.perf_counter()
    failure_reason(text, False)
    assert time.perf_counter() - t < 0.5
