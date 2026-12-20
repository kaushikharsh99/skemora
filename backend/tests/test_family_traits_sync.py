"""Verify frontend/src/engine/families/traits.json stays in 1:1 parity with Python trait sets."""
from __future__ import annotations

import json
from pathlib import Path

from app.engine.spec import (
    ENCODER_ONLY_MODEL_TYPES,
    POST_NORM_MODEL_TYPES,
    QK_NORM_MODEL_TYPES,
    SANDWICH_NORM_MODEL_TYPES,
    VISION_ARCHS,
    VISION_MODEL_TYPES,
)
from app.graph.topology import MOE_TYPES

TRAITS_PATH = (
    Path(__file__).resolve().parents[2]
    / "frontend"
    / "src"
    / "engine"
    / "families"
    / "traits.json"
)


def test_family_traits_json_matches_python() -> None:
    assert TRAITS_PATH.exists(), f"Missing shared traits file: {TRAITS_PATH}"
    traits = json.loads(TRAITS_PATH.read_text(encoding="utf-8"))

    assert set(traits["qkNormModelTypes"]) == QK_NORM_MODEL_TYPES
    assert set(traits["postNormModelTypes"]) == POST_NORM_MODEL_TYPES
    assert set(traits["sandwichNormModelTypes"]) == SANDWICH_NORM_MODEL_TYPES
    assert set(traits["encoderOnlyModelTypes"]) == ENCODER_ONLY_MODEL_TYPES
    assert set(traits["visionModelTypes"]) == VISION_MODEL_TYPES
    assert set(traits["visionArchitectures"]) == VISION_ARCHS
    assert set(traits["moeTypes"]) == MOE_TYPES


def test_bart_attention_uses_separate_head_widths() -> None:
    from app.engine.spec import parse_config

    def estimate(encoder_heads: int, **overrides: int | str) -> int:
        return parse_config(
            {
                "model_type": "bart",
                "architectures": ["BartForConditionalGeneration"],
                "is_encoder_decoder": True,
                "d_model": 512,
                "encoder_layers": 3,
                "decoder_layers": 6,
                "encoder_attention_heads": encoder_heads,
                "decoder_attention_heads": 4,
                "encoder_ffn_dim": 2048,
                "decoder_ffn_dim": 2048,
                "vocab_size": 5000,
                **overrides,
            },
            "bart-test",
        ).total_params

    assert estimate(8, d_kv="64") == estimate(8, d_kv=64)
    assert estimate(8) == estimate(4)
    assert estimate(4) == estimate(4, head_dim=128)
    extra = 3 * 4 * 512 * 4 * 64
    for explicit in ({"d_kv": 64}, {"head_dim": 64}):
        assert estimate(8, **explicit) - estimate(4, **explicit) == extra


def test_batch_c_seq2seq_and_florence2_parity() -> None:
    from app.engine.spec import parse_config
    from app.graph.mapping import map_tensor_full

    t5 = parse_config(
        {
            "model_type": "t5",
            "architectures": ["T5ForConditionalGeneration"],
            "is_encoder_decoder": True,
            "d_model": 512,
            "d_ff": 2048,
            "d_kv": 64,
            "layer_norm_epsilon": 1e-6,
            "num_heads": 8,
            "num_layers": 6,
            "vocab_size": 32128,
            "relative_attention_num_buckets": 32,
        },
        "google-t5/t5-small",
    )
    assert t5.modality == "encoder_decoder"
    assert t5.norm_type == "rmsnorm"
    assert t5.encoder_decoder is not None
    assert t5.encoder_decoder.encoder_layers == 6
    assert t5.encoder_decoder.decoder_layers == 6
    assert t5.total_params == 60_506_112
    assert t5.kv_cache_per_token_bytes == 6 * 2 * 8 * 64 * 2

    c2 = parse_config(
        {
            "model_type": "t5",
            "architectures": ["Chronos2Model"],
            "chronos_config": {"context_length": 8192, "input_patch_size": 16},
            "d_model": 768,
            "d_ff": 3072,
            "d_kv": 64,
            "layer_norm_epsilon": 1e-6,
            "num_heads": 12,
            "num_layers": 12,
            "rope_theta": 10000.0,
            "vocab_size": 2,
        },
        "autogluon/chronos-2",
    )
    assert c2.modality == "encoder_only"
    assert c2.norm_type == "rmsnorm"
    assert c2.context_length == 8192
    assert c2.kv_cache_per_token_bytes == 0

    fl = parse_config(
        {
            "model_type": "florence2",
            "architectures": ["Florence2ForConditionalGeneration"],
            "projection_dim": 768,
            "vision_config": {
                "model_type": "davit",
                "dim_embed": [128, 256, 512, 1024],
                "depths": [1, 1, 9, 1],
                "num_heads": [4, 8, 16, 32],
                "patch_size": [7, 3, 3, 3],
                "window_size": 12,
            },
            "text_config": {
                "is_encoder_decoder": True,
                "d_model": 768,
                "encoder_layers": 6,
                "decoder_layers": 6,
                "encoder_attention_heads": 12,
                "decoder_attention_heads": 12,
                "encoder_ffn_dim": 3072,
                "decoder_ffn_dim": 3072,
                "vocab_size": 51289,
                "max_position_embeddings": 1024,
                "normalize_before": False,
            },
        },
        "microsoft/Florence-2-base",
    )
    assert fl.modality == "encoder_decoder"
    assert fl.vision is not None and fl.vision.num_layers == 12
    assert fl.projector is not None and fl.projector.in_dim == 1024 and fl.projector.out_dim == 768

    assert map_tensor_full("decoder.block.0.layer.1.EncDecAttention.k.weight")[:3] == ("decoder", 0, "cross_attention")
    assert map_tensor_full("encoder.block.0.layer.0.SelfAttention.q.weight")[:3] == ("encoder", 0, "attention")
    assert map_tensor_full("language_model.model.decoder.layers.0.encoder_attn.k_proj.weight")[:3] == ("decoder", 0, "cross_attention")

    pythia = parse_config(
        {
            "model_type": "gpt_neox",
            "hidden_size": 768,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "intermediate_size": 3072,
            "vocab_size": 50304,
            "max_position_embeddings": 2048,
            "use_parallel_residual": True,
        },
        "EleutherAI/pythia-160m",
    )
    assert pythia.parallel_block is True
    assert pythia.norm_mode == "parallel"
