"""Regression tests for backend issues #111, #112, #113, #115, #118, and #127."""
from __future__ import annotations

import json
import pathlib

from app import main as api_main
from app.engine.spec import parse_config
from app.graph.tensors import TensorInfo
from app.graph.topology import build_graph

FIX = pathlib.Path(__file__).resolve().parent / "fixtures"


def test_111_ssm_and_hybrid_kv_cache():
    mamba = parse_config(
        {
            "model_type": "mamba",
            "hidden_size": 768,
            "num_hidden_layers": 24,
            "vocab_size": 50280,
            "state_size": 16,
            "expand": 2,
        },
        "state-spaces/mamba-130m",
    )
    assert mamba.kv_cache_per_token_bytes == 0

    jamba = parse_config(
        {
            "model_type": "jamba",
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 65536,
            "attn_layer_period": 8,
            "attn_layer_offset": 4,
        },
        "ai21labs/jamba-test",
    )
    assert jamba.kv_cache_per_token_bytes == 4 * 2 * 8 * 128 * 2


def test_112_t5_graph_includes_encoder_decoder_and_cross_attention():
    cfg = {
        "is_encoder_decoder": True,
        "model_type": "t5",
        "architectures": ["T5ForConditionalGeneration"],
        "num_layers": 6,
        "num_decoder_layers": 4,
        "num_heads": 8,
        "d_model": 512,
        "d_ff": 2048,
        "d_kv": 64,
        "vocab_size": 32128,
    }
    spec = parse_config(cfg, "google-t5/t5-test")
    g_cfg = build_graph("google-t5/t5-test", spec, [], False, "config only")
    node_map = {n.id: n for n in g_cfg.nodes}
    assert "encoder_blocks" in node_map and node_map["encoder_blocks"].collapsed_count == 6
    assert "blocks" in node_map and node_map["blocks"].collapsed_count == 4
    assert any(e.src == "encoder_final_norm" and e.dst == "blocks" and e.kind == "cross_attention" for e in g_cfg.edges)
    assert g_cfg.validate_graph() == []

    enc_tensor = TensorInfo("encoder.block.0.layer.0.SelfAttention.q.weight", (512, 512), "BF16", 512 * 512, 512 * 512 * 2, "model.safetensors")
    g_ts = build_graph("google-t5/t5-test", spec, [enc_tensor], True, None)
    assert g_ts.validate_graph() == []
    assert any(n.id == "encoder_block:0" for n in g_ts.nodes)


def test_113_bert_classifier_vs_masked_lm_vs_headless():
    base = {
        "model_type": "bert",
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
        "vocab_size": 30522,
    }
    cls_spec = parse_config({**base, "architectures": ["BertForSequenceClassification"], "num_labels": 3}, "bert-cls")
    g_cls = build_graph("bert-cls", cls_spec, [], False, None)
    node_map = {n.id: n for n in g_cls.nodes}
    assert "lm_head" not in node_map
    assert node_map["classifier_head"].out_dim == 3
    assert g_cls.validate_graph() == []

    mlm_spec = parse_config({**base, "architectures": ["BertForMaskedLM"]}, "bert-mlm")
    g_mlm = build_graph("bert-mlm", mlm_spec, [], False, None)
    assert any(n.id == "lm_head" and n.out_dim == 30522 for n in g_mlm.nodes)
    assert g_mlm.validate_graph() == []

    enc_spec = parse_config({**base, "architectures": ["BertModel"]}, "bert-base")
    g_enc = build_graph("bert-base", enc_spec, [], False, None)
    assert not any(n.id in ("lm_head", "classifier_head") for n in g_enc.nodes)
    assert g_enc.validate_graph() == []


def test_115_layer_graph_edges_have_resolvable_endpoints(monkeypatch):
    cfg = json.loads((FIX / "llama3_8b.json").read_text(encoding="utf-8"))
    spec = parse_config(cfg, "a/b")
    api_main._cache.clear()
    monkeypatch.setattr(api_main, "load_spec_cached", lambda model: spec)
    monkeypatch.setattr(api_main, "_inventory_cached", lambda model: ([], False, None))

    res = api_main.graph("a/b", 2)
    ids = {n["id"] for n in res["nodes"]}
    assert "block:2" in ids
    assert res["parents"] == ["blocks"]
    for e in res["edges"]:
        assert e["src"] in ids and e["dst"] in ids


def test_118_missing_text_dims_suppress_incomplete_totals():
    minimal = parse_config({"model_type": "llama", "hidden_size": 512, "num_hidden_layers": 4}, "minimal-llama")
    assert minimal.attention.num_heads == 0
    assert minimal.intermediate_size == 0
    assert minimal.total_params == 0
    assert minimal.kv_cache_per_token_bytes == 0
    assert minimal.missing_dims is not None
    assert {"num_attention_heads", "intermediate_size", "vocab_size"} <= set(minimal.missing_dims)


def test_127_mllama_excludes_static_cross_attention_layers_from_kv():
    cfg = json.loads((FIX / "llama3_2_11b_vision.json").read_text(encoding="utf-8"))
    spec = parse_config(cfg, "meta-llama/Llama-3.2-11B-Vision")
    assert spec.kv_cache_per_token_bytes == 32 * 2 * 8 * 128 * 2
