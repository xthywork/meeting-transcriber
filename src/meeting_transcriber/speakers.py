"""跨段說話人對應：模型的 S01、S02 只在同一段內一致，以聲紋對應各段的說話人，換成整場統一的 P01、P02。

做法：
1. 每段每位說話人取 1.5 秒以上的句子（每句最多 10 秒，合計最多 60 秒），以 ECAPA 計算聲紋後取平均。
2. 平均連結的階層式分群：相似度高於門檻才合併；同一段內的不同編號一律視為不同人。
3. 沒有 1.5 秒以上句子的說話人，以其全部語句計算聲紋，併入最相似且同段無衝突的群；低於門檻則視為新的說話人。
4. 依說話總時間由多到少編為 P01、P02…
"""
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .audio import SAMPLE_RATE
from .transcriber import Utterance

THRESHOLD = 0.5
MIN_UTTERANCE = 1.5
MAX_UTTERANCE = 10
MAX_PER_SPEAKER = 60
MIN_SHORT_TOTAL = 0.3       # 語句總長低於此秒數時不計算聲紋
MIN_SPAN = 0.1              # 短於此秒數的語句不納入聲紋計算


def _embed(encoder, audio: np.ndarray, spans) -> np.ndarray:
    vectors = []
    with torch.inference_mode():
        for a, b in spans:
            clip = torch.from_numpy(audio[int(a * SAMPLE_RATE):int(b * SAMPLE_RATE)].copy())[None]
            v = encoder.encode_batch(clip.to("cuda")).squeeze().float().cpu().numpy()
            vectors.append(v / np.linalg.norm(v))
    e = np.mean(vectors, axis=0)
    return e / np.linalg.norm(e)


def _cluster(keys, sim) -> list[list[int]]:
    groups = [[i] for i in range(len(keys))]
    while True:
        best, pair = THRESHOLD, None
        for x, y in itertools.combinations(range(len(groups)), 2):
            if {keys[i][0] for i in groups[x]} & {keys[i][0] for i in groups[y]}:
                continue
            s = float(np.mean(sim[np.ix_(groups[x], groups[y])]))
            if s > best:
                best, pair = s, (x, y)
        if not pair:
            return groups
        x, y = pair
        groups[x] += groups.pop(y)


def assign_speakers(utterances: list[Utterance], audio: np.ndarray, model_dir: Path) -> dict[tuple[int, str], str]:
    """回傳 {(段, 段內編號): 整場編號}。audio 是整份錄音（16 kHz 單聲道）。"""
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    spans = defaultdict(list)
    for u in utterances:
        spans[(u.segment, u.speaker)].append((u.start, u.end))
    talk = {k: sum(b - a for a, b in ivs) for k, ivs in spans.items()}
    # pretrained_path 指向本機資料夾，避免 speechbrain 連網下載；以複製取代捷徑（Windows 建立捷徑需要管理員權限）
    model_dir = str(model_dir.resolve())
    encoder = EncoderClassifier.from_hparams(source=model_dir, savedir=model_dir,
                                             overrides={"pretrained_path": model_dir},
                                             local_strategy=LocalStrategy.COPY, run_opts={"device": "cuda:0"})
    try:
        main_keys, main_embs, short = [], [], {}
        for key, ivs in sorted(spans.items()):
            picked, total = [], 0.0
            for a, b in sorted((iv for iv in ivs if iv[1] - iv[0] >= MIN_UTTERANCE), key=lambda iv: iv[0] - iv[1]):
                if total >= MAX_PER_SPEAKER:
                    break
                b = min(b, a + MAX_UTTERANCE)
                picked.append((a, b))
                total += b - a
            if picked:
                main_keys.append(key)
                main_embs.append(_embed(encoder, audio, picked))
            else:
                usable = [(a, b) for a, b in ivs if b - a >= MIN_SPAN]
                if sum(b - a for a, b in usable) >= MIN_SHORT_TOTAL:
                    short[key] = _embed(encoder, audio, usable)
    finally:
        del encoder
        torch.cuda.empty_cache()

    groups = _cluster(main_keys, np.stack(main_embs) @ np.stack(main_embs).T) if main_keys else []
    members = [[main_keys[i] for i in g] for g in groups]
    centers = [np.mean([main_embs[i] for i in g], axis=0) for g in groups]
    for key, e in short.items():
        options = [(float(e @ c / np.linalg.norm(c)), n) for n, c in enumerate(centers)
                   if key[0] not in {k[0] for k in members[n]}]
        best = max(options, default=(0, None))
        if best[0] > THRESHOLD:
            members[best[1]].append(key)
        else:
            members.append([key])
            centers.append(e)
    for key in spans:                      # 語句過短、無法計算聲紋的說話人各自視為一人
        if not any(key in m for m in members):
            members.append([key])

    members.sort(key=lambda m: -sum(talk[k] for k in m))
    return {k: f"P{n + 1:02d}" for n, m in enumerate(members) for k in m}
