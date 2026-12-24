#!/usr/bin/env python3
"""Export every non-toy number used by the "What is inside AI?" landing film.

Runs Qwen/Qwen3-0.6B locally and writes compact files to frontend/public/film/.
Nothing here is hand-typed: if a caption needs a number, it must come from this script.

Setup (from the repository root; downloads about 1.5 GB of weights on first run):
    uv venv -p 3.13 .venv
    uv pip install -p .venv/bin/python torch transformers safetensors numpy
    .venv/bin/python scripts/export_film_data.py          # everything
    .venv/bin/python scripts/export_film_data.py --walls  # only the weight pictures

Weights are stored as BF16 and run here in float32, so sums can be reproduced
in JavaScript. Layer and head indices in the files are zero-based.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
OUT = Path(__file__).resolve().parents[1] / "frontend" / "public" / "film"
PROMPT = "The capital of France is"
WARMUP = "My favourite sandwich is peanut butter and"
LULLABY = "Write a short lullaby for a tired toaster."
ANSWER = " Paris"
FRANCE_POS, IS_POS = 3, 4
# The film follows one head on floor one: the layer-0 head that looks hardest at " France".
LAYER = 0
TILE = 64  # rows and columns of exact weights kept around the Deep Zoom target
TEMPERATURES = (0.0, 0.3, 0.7, 1.0, 1.2, 1.5)
SEED = 0


def sig(values, digits: int = 5):
    """Round to significant digits so the JSON stays small."""
    if isinstance(values, torch.Tensor):
        values = values.tolist()
    if isinstance(values, list):
        return [sig(v, digits) for v in values]
    return float(f"{values:.{digits}g}")


def write_json(name: str, data) -> None:
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (OUT / name).write_text(text + "\n", encoding="utf-8")


def bf16_bits(value: float) -> str:
    raw = torch.tensor([value], dtype=torch.bfloat16).view(torch.int16).item() & 0xFFFF
    return f"{raw:016b}"


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class Exporter:
    def __init__(self) -> None:
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.float32, attn_implementation="eager"
        ).eval()
        self.cfg = self.model.config
        self.layers = self.model.model.layers
        self.ids = self.tok(PROMPT, return_tensors="pt").input_ids
        answer = self.tok(ANSWER).input_ids
        assert len(answer) == 1
        self.answer = answer[0]

    def text(self, token_id) -> str:
        return self.tok.decode([int(token_id)])

    def top(self, probs: torch.Tensor, k: int):
        best = probs.topk(k)
        return [
            {"id": int(i), "text": self.text(i), "p": sig(float(p))}
            for p, i in zip(best.values, best.indices)
        ]

    def guess(self, probs: torch.Tensor, k: int = 5):
        p = probs[self.answer]
        return {"answerP": sig(float(p)), "answerRank": int((probs > p).sum()) + 1, "top": self.top(probs, k)}

    def forward(self):
        """One clean run, keeping the intermediate values of the followed layer."""
        kept: dict[str, torch.Tensor] = {}
        layer = self.layers[LAYER]
        modules = {
            "normed": layer.input_layernorm,
            "q": layer.self_attn.q_proj,
            "k": layer.self_attn.k_proj,
            "v": layer.self_attn.v_proj,
            "mlp_in": layer.post_attention_layernorm,
            "gate": layer.mlp.gate_proj,
            "up": layer.mlp.up_proj,
            "mlp_out": layer.mlp,
            "attn_out": layer.self_attn.o_proj,
        }
        hooks = [
            mod.register_forward_hook(lambda _m, _i, out, key=key: kept.__setitem__(key, out[0].clone()))
            for key, mod in modules.items()
        ]
        out = self.model(self.ids, output_hidden_states=True, output_attentions=True)
        for hook in hooks:
            hook.remove()
        return out, kept

    def attention_scores(self, kept, head: int):
        """Recompute one head from its Q and K: normalise, rotate, dot, scale, mask, softmax."""
        attn, d = self.layers[LAYER].self_attn, self.cfg.head_dim
        kv = head // attn.num_key_value_groups
        q = attn.q_norm(kept["q"][:, head * d : (head + 1) * d])
        k = attn.k_norm(kept["k"][:, kv * d : (kv + 1) * d])
        cos, sin = self.model.model.rotary_emb(q, torch.arange(len(q))[None])
        q = q * cos[0] + rotate_half(q) * sin[0]
        k = k * cos[0] + rotate_half(k) * sin[0]
        scores = q @ k.T / math.sqrt(d)
        masked = scores.masked_fill(torch.ones_like(scores).triu(1).bool(), -math.inf)
        return scores, masked.softmax(-1)

    def one_number(self, kept, head: int):
        """Slides 18, 19 and 27: one row of q_proj, its 1,024 products and the target weight."""
        weight, x, d = self.layers[LAYER].self_attn.q_proj.weight, kept["normed"][IS_POS], self.cfg.head_dim
        outputs = kept["q"][IS_POS, head * d : (head + 1) * d]
        row = head * d + int(outputs.abs().argmax())
        products = weight[row].double() * x.double()
        col = int(products.abs().argmax())
        total = float(products.sum())
        actual = float(kept["q"][IS_POS, row])
        assert math.isclose(total, actual, abs_tol=1e-4), (total, actual)
        value = float(weight[row, col])
        return {
            "tensor": f"model.layers.{LAYER}.self_attn.q_proj.weight",
            "row": row,
            "col": col,
            "value": value,
            "bits": bf16_bits(value),
            "x": sig(x, 9),
            "w": sig(weight[row], 9),
            "sum": total,
            "modelValue": actual,
        }

    def weight_wall(self, row: int, col: int):
        weight = self.layers[LAYER].self_attn.q_proj.weight
        r0 = min(max(row - TILE // 2, 0), weight.shape[0] - TILE)
        c0 = min(max(col - TILE // 2, 0), weight.shape[1] - TILE)
        tile = weight[r0 : r0 + TILE, c0 : c0 + TILE].to(torch.bfloat16).view(torch.int16)
        (OUT / "qproj-tile.bf16").write_bytes(tile.numpy().astype("<i2").tobytes())
        overview = F.avg_pool2d(weight.abs()[None, None], 8)[0, 0]  # 256 x 128 mean magnitudes
        scale = float(overview.max())
        (OUT / "qproj-overview.u8").write_bytes((overview / scale * 255).round().byte().numpy().tobytes())
        return {
            "shape": list(weight.shape),
            "tile": {"row": r0, "col": c0, "size": TILE},
            "overview": {"rows": 256, "cols": 128, "max": sig(scale), "kind": "mean absolute value of 8x8 cells"},
        }

    def walls(self, kept) -> None:
        """The full q_proj picture (loaded only when zoomed) and small pictures of its siblings."""
        attn = self.layers[LAYER].self_attn
        clip = float(attn.q_proj.weight.abs().quantile(0.995)) if attn.q_proj.weight.numel() < 2**24 else 1.0
        full = (attn.q_proj.weight / clip).clamp(-1, 1) * 127 + 128
        (OUT / "qproj-wall.u8").write_bytes(full.round().byte().numpy().tobytes())
        for name in ("k_proj", "v_proj", "o_proj"):
            small = F.avg_pool2d(getattr(attn, name).weight.abs()[None, None], 8)[0, 0]
            (OUT / f"{name.replace('_', '')}-overview.u8").write_bytes(
                (small / small.max() * 255).round().byte().numpy().tobytes()
            )
        write_json("qproj-out.json", {"position": IS_POS, "clip": sig(clip), "values": sig(kept["q"][IS_POS], 4)})

    def neighbours(self, token_id: int, near: int = 40, far: int = 1500):
        table = self.model.model.embed_tokens.weight
        cos = F.cosine_similarity(table, table[token_id][None])
        best = cos.topk(near + 1)
        words = [i for i in range(20000) if self.text(i).strip().isalpha() and self.text(i).isascii()]
        rng = np.random.default_rng(SEED)
        prompt_ids = self.ids[0].tolist()
        special = list(dict.fromkeys(best.indices.tolist() + prompt_ids + [self.answer]))
        others = [int(i) for i in rng.choice(words, far, replace=False) if int(i) not in special]
        chosen = special + others
        # Flattening 1,024 directions to 3 keeps only a few percent of the variance, so a plain
        # projection would lie about who is near. Distance from the centre is the real cosine
        # distance; only the direction around the centre comes from the flattened view.
        points = F.normalize(table[chosen], dim=-1)
        centred = points - points[chosen.index(token_id)]
        _, _, basis = torch.linalg.svd(centred - centred.mean(0), full_matrices=False)
        xyz = F.normalize(centred @ basis[:3].T, dim=-1) * (1 - cos[chosen, None]).clamp(min=0)
        return {
            "of": self.text(token_id),
            "nearest": [{"id": int(i), "text": self.text(i), "cos": sig(float(c), 4)} for c, i in zip(best.values[1:], best.indices[1:])],
            "answerCos": sig(float(cos[self.answer]), 4),
            "stars": [[i, self.text(i), *sig(p, 3)] for i, p in zip(chosen, xyz)],
            "note": "distance from the centre is 1 - cosine similarity; direction is a flattened view of 1,024",
        }

    def damage(self, clean: torch.Tensor, one, head: int):
        """Slide 27. Wipe each head and each MLP block in turn, batched for speed."""
        d, heads, n = self.cfg.head_dim, self.cfg.num_attention_heads, len(self.layers)
        batch = self.ids.repeat(heads, 1)
        head_grid = []
        for layer in self.layers:
            def wipe_heads(_m, args):
                x = args[0].clone()
                for h in range(heads):
                    x[h, :, h * d : (h + 1) * d] = 0
                return (x,)

            hook = layer.self_attn.o_proj.register_forward_pre_hook(wipe_heads)
            head_grid.append(self.model(batch, logits_to_keep=1).logits[:, -1].softmax(-1))
            hook.remove()
        hooks = []
        for i, layer in enumerate(self.layers):
            def wipe_mlp(_m, _i, out, i=i):
                out = out.clone()
                out[i] = 0
                return out

            hooks.append(layer.mlp.register_forward_hook(wipe_mlp))
        mlp = self.model(self.ids.repeat(n, 1), logits_to_keep=1).logits[:, -1].softmax(-1)
        for hook in hooks:
            hook.remove()

        weight = self.layers[LAYER].self_attn.q_proj.weight
        original = weight[one["row"], one["col"]].item()
        numbers = []
        for label, value in (("zero", 0.0), ("flip", -original), ("times10", original * 10)):
            weight[one["row"], one["col"]] = value
            numbers.append({"change": label, "to": sig(value), **self.guess(self.model(self.ids).logits[0, -1].softmax(-1))})
        weight[one["row"], one["col"]] = original
        again = self.model(self.ids).logits[0, -1].softmax(-1)
        assert torch.equal(again, clean), "weight was not restored"

        def summary(rows):
            p = torch.stack([r[self.answer] for r in rows])
            return {"answerP": sig(p, 4), "stillTop": int(sum(int(r.argmax()) == self.answer for r in rows)), "of": len(rows)}

        flat = [r for grid in head_grid for r in grid]
        worst = min(range(len(flat)), key=lambda i: float(flat[i][self.answer]))
        return {
            "clean": self.guess(clean),
            "oneNumber": {"row": one["row"], "col": one["col"], "from": original, "runs": numbers},
            "oneHead": {"layer": LAYER, "head": head, **self.guess(head_grid[LAYER][head])},
            "worstHead": {"layer": worst // heads, "head": worst % heads, **self.guess(flat[worst])},
            "oneMlp": {"layer": LAYER, **self.guess(mlp[LAYER])},
            "allHeads": summary(flat),
            "allMlps": summary(list(mlp)),
        }

    def continuations(self, length: int = 24):
        runs = []
        for temp in TEMPERATURES:
            rng = torch.Generator().manual_seed(SEED)
            ids, picks, cache = self.ids, [], None
            step = ids
            for _ in range(length):
                out = self.model(step, cache=cache, use_cache=True)
                cache, logits = out.cache, out.logits[0, -1]
                probs = (logits / temp).softmax(-1) if temp else logits.softmax(-1)
                nxt = int(torch.multinomial(probs, 1, generator=rng)) if temp else int(logits.argmax())
                picks.append({"id": nxt, "text": self.text(nxt), "p": sig(float(probs[nxt]), 4)})
                if nxt == self.cfg.eos_token_id:
                    break
                step = torch.tensor([[nxt]])
            runs.append({"temperature": temp, "picks": picks, "text": self.tok.decode([p["id"] for p in picks])})
        return runs

    def lullaby(self):
        chat = self.tok.apply_chat_template(
            [{"role": "user", "content": LULLABY}],
            add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True,
        )
        # Always taking the top pick makes this small model loop ("oh, oh, oh"), so use the
        # non-thinking sampling settings its authors recommend, with a fixed seed.
        torch.manual_seed(SEED)
        out = self.model.generate(**chat, max_new_tokens=120, do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
        return {
            "prompt": LULLABY,
            "output": self.tok.decode(out[0, chat["input_ids"].shape[1] :], skip_special_tokens=True),
            "settings": f"chat format, thinking off, temperature 0.7, top-p 0.8, top-k 20, seed {SEED}",
        }

    def run(self, only_walls: bool = False) -> None:
        OUT.mkdir(parents=True, exist_ok=True)
        out, kept = self.forward()
        self.walls(kept)
        if only_walls:
            return
        logits, clean = out.logits[0, -1], out.logits[0, -1].softmax(-1)
        if int(clean.argmax()) != self.answer:
            raise SystemExit(f"The top guess is {self.text(clean.argmax())!r}, not {ANSWER!r}. Rewrite the film first.")

        attn = torch.stack([a[0] for a in out.attentions])
        head = int(attn[LAYER, :, IS_POS, FRANCE_POS].argmax())
        scores, shares = self.attention_scores(kept, head)
        assert torch.allclose(shares, attn[LAYER, head], atol=1e-5), "recomputed attention differs"
        one = self.one_number(kept, head)

        norm, lm_head = self.model.model.norm, self.model.lm_head
        floors = []
        for i in range(1, len(self.layers) + 1):
            h = out.hidden_states[i][0, -1]
            h = h if i == len(self.layers) else norm(h)  # the last state is already normalised
            floors.append(self.guess(lm_head(h).softmax(-1), 3))
        gate = F.silu(kept["gate"][IS_POS])
        inner = gate * kept["up"][IS_POS]
        assert torch.allclose(self.layers[LAYER].mlp.down_proj(inner), kept["mlp_out"][IS_POS], atol=1e-3)
        warm = self.model(self.tok(WARMUP, return_tensors="pt").input_ids).logits[0, -1].softmax(-1)
        table, d = self.model.model.embed_tokens.weight, self.cfg.head_dim
        kv = head // self.layers[LAYER].self_attn.num_key_value_groups

        write_json("film.json", {
            "meta": {
                "model": MODEL, "revision": REVISION, "torch": torch.__version__, "transformers": transformers.__version__,
                "dtype": "BF16 weights, float32 arithmetic", "seed": SEED, "script": "scripts/export_film_data.py",
            },
            "prompt": {"text": PROMPT, "tokens": [{"id": int(i), "text": self.text(i)} for i in self.ids[0]]},
            "warmup": {"text": WARMUP, "top": self.top(warm, 8)},
            "answer": {"id": self.answer, "text": ANSWER},
            "focus": {"layer": LAYER, "head": head, "kvHead": kv},
            "one": one,
            "wall": self.weight_wall(one["row"], one["col"]),
            "matchmaking": {"scores": sig(scores[IS_POS]), "shares": sig(shares[IS_POS])},
            "floors": floors,
            "final": {"top": self.top(clean, 40), "tableRows": len(clean), "minLogit": sig(float(logits.min())), "maxLogit": sig(float(logits.max()))},
            "damage": self.damage(clean, one, head),
            "continuations": self.continuations(),
            "lullaby": self.lullaby(),
        })
        span = logits.max() - logits.min()
        (OUT / "city.u8").write_bytes(((logits - logits.min()) / span * 255).round().byte().numpy().tobytes())
        write_json("attention.json", {"axes": ["layer", "head", "from", "to"], "shares": [[[[round(v, 3) for v in r] for r in h] for h in l] for l in attn.tolist()]})
        write_json("strips.json", {
            "embedding": sig(table[self.ids[0]], 3),
            "normed": sig(kept["normed"], 3),
            "q": sig(kept["q"][:, head * d : (head + 1) * d], 3),
            "k": sig(kept["k"][:, kv * d : (kv + 1) * d], 3),
            "v": sig(kept["v"][:, kv * d : (kv + 1) * d], 3),
            "attentionNote": sig(kept["attn_out"][IS_POS], 3),
            "mlpNote": sig(kept["mlp_out"][IS_POS], 3),
        })
        write_json("mlp.json", {"position": IS_POS, "gate": sig(gate, 3), "up": sig(kept["up"][IS_POS], 3), "passed": sig(inner, 3)})
        write_json("galaxy.json", self.neighbours(int(self.ids[0, FRANCE_POS])))
        for path in sorted(OUT.iterdir()):
            print(f"{path.name:22}{path.stat().st_size / 1024:9.1f} KB")


if __name__ == "__main__":
    torch.manual_seed(SEED)
    with torch.no_grad():
        Exporter().run(only_walls="--walls" in sys.argv[1:])
