"""比對加速解碼（CUDA Graph）與 Transformers generate 的速度與輸出。

升級 Transformers、PyTorch 或更換模型後執行，確認加速解碼仍然正確：
    ~/.local/share/uv/tools/meeting-transcriber/bin/python tools/verify_decode.py 錄音.m4a
    （Windows：%USERPROFILE%\\AppData\\Roaming\\uv\\tools\\meeting-transcriber\\Scripts\\python.exe）

選項：--minutes 每段分鐘數（預設 5）、--batch 同時段數（預設 3）、--tokens 比對的字數（預設 500）、
      --start 從錄音第幾秒開始取段（預設 0）。

判讀：
- 兩者的輸出不會逐字相同；同樣是 Transformers，只要同時轉錄的段數不同，也會在某處開始不同。
  因此另外列出「Transformers 單段 vs 同批」的分歧位置作為對照。
- 加速版的分歧位置與對照差不多（通常在數十到數百字之後）屬正常的數值誤差。
- 在前幾個字就不同、輸出亂碼或重複同一個字，代表加速解碼有問題：
  請以 MTR_DECODE=hf 改回一般解碼，並回報問題。
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from meeting_transcriber import graphdecode, kvcache  # noqa: E402
from meeting_transcriber.audio import read_segment  # noqa: E402
from meeting_transcriber.config import WEIGHTS_DIR  # noqa: E402
from meeting_transcriber.memory import MemoryModel  # noqa: E402
from meeting_transcriber.transcriber import Transcriber  # noqa: E402
from meeting_transcriber.weights import ensure_weights  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="比對加速解碼與 Transformers generate 的速度與輸出")
    ap.add_argument("audio", type=Path)
    ap.add_argument("--minutes", type=float, default=5)
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=500)
    ap.add_argument("--start", type=float, default=0)
    args = ap.parse_args()
    if args.tokens < 2:
        ap.error("--tokens 至少為 2（每步時間以第 2 字之後計算）")

    model_dir, _ = ensure_weights(WEIGHTS_DIR)
    tr = Transcriber(model_dir, MemoryModel.from_model_dir(model_dir), log=print)
    reason = graphdecode.unsupported_reason(tr.model.config.text_config, tr.model.generation_config)
    if reason:
        sys.exit(f"{reason}：mtr 會自動改用一般解碼，不需比對")
    seg = args.minutes * 60
    audios = [read_segment(args.audio, args.start + i * seg, args.start + (i + 1) * seg)
              for i in range(args.batch)]

    def inputs_for(chunk):
        x = tr.processor(text=[tr.prompt] * len(chunk), audio=chunk, return_tensors="pt").to("cuda")
        x["input_features"] = x["input_features"].to(torch.bfloat16)
        return x

    def run(chunk, n, fast):
        """回傳 (新產生的 token, 秒數)。不在結束符號停下，以便比對固定字數。"""
        x = inputs_for(chunk)
        length = x["input_ids"].shape[1]
        kvcache.CAPACITY = length + n + 8
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.inference_mode():
            if fast:
                out = graphdecode.generate(tr.model, x, n, eos=set())
            else:
                out = tr.model.generate(**x, max_new_tokens=n, min_new_tokens=n, do_sample=False)[:, length:]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        kvcache.CAPACITY = 0
        torch.cuda.empty_cache()
        return out, dt

    def step_ms(fast):
        run(audios, 3, fast)                                  # 暖機
        _, t1 = run(audios, 1, fast)
        out, tn = run(audios, args.tokens, fast)
        return out, (tn - t1) / (args.tokens - 1) * 1000

    hf, hf_ms = step_ms(False)
    fast, fast_ms = step_ms(True)
    single = [run(audios[i:i + 1], args.tokens, False)[0][0] for i in range(args.batch)]

    def first_diff(a, b):
        d = (a != b).nonzero()
        return str(d[0].item()) if len(d) else "相同"

    print(f"\n每段 {args.minutes:g} 分鐘 × {args.batch} 段，比對前 {args.tokens} 字")
    print(f"每步時間：Transformers {hf_ms:.1f} ms，加速解碼 {fast_ms:.1f} ms（{hf_ms / fast_ms:.1f} 倍）")
    print("各段開始不同的位置（第幾字）：")
    for i in range(args.batch):
        print(f"  第 {i + 1} 段：加速 vs Transformers {first_diff(fast[i], hf[i]):>4}　"
              f"｜對照：Transformers 單段 vs 同批 {first_diff(single[i], hf[i]):>4}")
    print("\n第 1 段開頭：")
    print("  Transformers：", tr.processor.tokenizer.decode(hf[0][:80]))
    print("  加速解碼　　：", tr.processor.tokenizer.decode(fast[0][:80]))


if __name__ == "__main__":
    main()
