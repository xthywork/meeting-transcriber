"""加速解碼的模型結構檢查：與手寫解碼不符時必須回報原因（改用 Transformers 的 generate）。"""
from transformers import GenerationConfig
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from meeting_transcriber.graphdecode import unsupported_reason

GEN = dict(bos_token_id=151643, eos_token_id=151645, pad_token_id=151643, max_new_tokens=5120)


def text_config(**kw):
    """MOSS-Transcribe-Diarize 的文字模型設定（Qwen3-0.6B），可覆寫個別欄位。"""
    base = dict(vocab_size=151936, hidden_size=1024, intermediate_size=3072, num_hidden_layers=28,
                num_attention_heads=16, num_key_value_heads=8, head_dim=128, hidden_act="silu",
                rope_parameters={"rope_type": "default", "rope_theta": 1000000}, attention_bias=False,
                tie_word_embeddings=True)
    base.update(kw)
    return Qwen3Config(**base)


def test_current_model_supported():
    assert unsupported_reason(text_config(), GenerationConfig(**GEN)) is None


def test_rope_scaling_rejected():
    rope = {"rope_type": "linear", "factor": 2.0, "rope_theta": 1000000}
    assert "位置編碼" in unsupported_reason(text_config(rope_parameters=rope), GenerationConfig(**GEN))


def test_attention_bias_rejected():
    assert "bias" in unsupported_reason(text_config(attention_bias=True), GenerationConfig(**GEN))


def test_sliding_window_rejected():
    cfg = text_config(use_sliding_window=True, sliding_window=4096, max_window_layers=0)
    assert "滑動視窗" in unsupported_reason(cfg, GenerationConfig(**GEN))


def test_activation_rejected():
    assert "激活函數" in unsupported_reason(text_config(hidden_act="gelu"), GenerationConfig(**GEN))


def test_other_model_type_rejected():
    cfg = text_config()
    cfg.model_type = "llama"
    assert "qwen3" in unsupported_reason(cfg, GenerationConfig(**GEN))


def test_extra_generation_settings_rejected():
    reason = unsupported_reason(text_config(), GenerationConfig(**GEN, no_repeat_ngram_size=3))
    assert "no_repeat_ngram_size" in reason
