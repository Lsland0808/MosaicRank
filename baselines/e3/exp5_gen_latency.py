"""Exp 5: Generative Qwen2.5-3B constrained-decoding inference latency benchmark.

Compares unmerged PEFT LoRA (bs=1) vs static merge_and_unload() (bs=1, 4, 8)
with exact left-padded batched Trie prefix-constrained decoding on 200 Search + 200 Rec pages.
"""

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from constrained_decode import Grammar, State
from fallback import restore
from prepare_inputs import ROOT, prepare
from prompt import CFG, Prompt
from weights import MODEL

OUT = ROOT / "supplement-20261230" / "exp5_gen_latency"
ADAPTERS = {
    "search": ROOT / "e3-g3/qwen25-3b-v1/shared/best",
    "rec": ROOT / "e3-g3/qwen25-3b-v1/decoupled/best",
}
B4_P95_MS = {"search": 1.529, "rec": 1.710}
N_PAGES = 200
N_WARMUP = 5


def build_inputs(pages, notes, prompt):
    items = []
    for p in pages:
        n = len(p["pid"])
        display = np.random.default_rng([CFG["seed"], p["qid"], 0]).permutation(n).tolist()
        if n <= 1:
            items.append((p, display, [], "single"))
            continue
        ids, _ = prompt.build(p, display, notes, True)
        if not ids:
            items.append((p, display, [], "budget"))
        else:
            items.append((p, display, ids, ""))
    return items


@torch.inference_mode()
def decode_batch(model, tok, g, batch_items, pad_id):
    """Exact left-padded batched constrained decoding with per-sample Grammar State."""
    active = [it for it in batch_items if it[3] == ""]
    results = {}
    for p, display, _, reason in batch_items:
        if reason != "":
            order, route = restore("", display, p["up"], reason)
            results[p["qid"]] = dict(
                qid=p["qid"], order=order, route=route, ttft_ms=0.0, e2e_ms=0.0
            )
    if not active:
        return [results[p["qid"]] for p, _, _, _ in batch_items]

    bs = len(active)
    max_len = max(len(it[2]) for it in active)
    input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device="cuda")
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long, device="cuda")
    for i, (_, _, ids, _) in enumerate(active):
        L = len(ids)
        input_ids[i, max_len - L :] = torch.tensor(ids, dtype=torch.long, device="cuda")
        attention_mask[i, max_len - L :] = 1

    position_ids = attention_mask.cumsum(-1) - 1
    position_ids.clamp_min_(0)
    next_pos = position_ids[:, -1:] + 1

    states = [State(g, len(it[0]["pid"])) for it in active]
    finished = [False] * bs
    gen_tokens = [[] for _ in range(bs)]
    kv = None

    torch.cuda.synchronize()
    t_start = time.perf_counter()
    ttft_ms = None

    for step in range(CFG["output"]):
        if kv is None:
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=True,
                logits_to_keep=1,
            )
        else:
            out = model(
                input_ids=next_tokens,
                attention_mask=attention_mask,
                position_ids=next_pos,
                past_key_values=kv,
                use_cache=True,
                logits_to_keep=1,
            )
            next_pos = next_pos + 1
        kv = out.past_key_values
        logits = out.logits[:, -1]

        chosen = []
        for i in range(bs):
            if finished[i]:
                chosen.append(pad_id)
                continue
            allowed = states[i].allowed()
            scores = logits[i, allowed]
            if not torch.isfinite(scores).all().item():
                raise FloatingPointError("nonfinite logits")
            token = allowed[scores.argmax().item()]
            if token == tok.eos_token_id:
                finished[i] = True
                chosen.append(pad_id)
            else:
                gen_tokens[i].append(token)
                if states[i].step(token):
                    finished[i] = True
                chosen.append(token)

        if step == 0:
            torch.cuda.synchronize()
            ttft_ms = (time.perf_counter() - t_start) * 1000.0

        if all(finished):
            break
        next_tokens = torch.tensor(chosen, dtype=torch.long, device="cuda").unsqueeze(1)
        attention_mask = torch.cat(
            [attention_mask, torch.ones((bs, 1), dtype=torch.long, device="cuda")],
            dim=1,
        )

    torch.cuda.synchronize()
    e2e_ms = (time.perf_counter() - t_start) * 1000.0
    for i, (p, display, _, _) in enumerate(active):
        raw = tok.decode(gen_tokens[i])
        order, route = restore(raw, display, p["up"], "")
        results[p["qid"]] = dict(
            qid=p["qid"], order=order, route=route, ttft_ms=ttft_ms, e2e_ms=e2e_ms
        )
    return [results[p["qid"]] for p, _, _, _ in batch_items]


def bench_mode(model, tok, g, items, bs, pad_id, mode_name, scene):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    # Warmup
    warm = [it for it in items if it[3] == ""][: max(bs, N_WARMUP)]
    for i in range(0, min(len(warm), max(bs, N_WARMUP)), bs):
        decode_batch(model, tok, g, warm[i : i + bs], pad_id)

    torch.cuda.reset_peak_memory_stats()
    rows = []
    batch_e2e = []
    batch_ttft = []
    total_start = time.perf_counter()
    for i in range(0, len(items), bs):
        chunk = items[i : i + bs]
        res = decode_batch(model, tok, g, chunk, pad_id)
        rows.extend(res)
        if any(it[3] == "" for it in chunk):
            batch_e2e.append(max(r["e2e_ms"] for r in res))
            batch_ttft.append(max(r["ttft_ms"] for r in res))
    torch.cuda.synchronize()
    total_ms = (time.perf_counter() - total_start) * 1000.0

    valid_rate = sum(r["route"] in ("ok", "single") for r in rows) / len(rows)
    budget_rate = sum(r["route"] == "budget" for r in rows) / len(rows)
    row = dict(
        scene=scene,
        mode=mode_name,
        status="ok",
        batch_size=bs,
        n_pages=len(rows),
        valid_rate=valid_rate,
        budget_rate=budget_rate,
        ttft_p50_ms=float(np.median(batch_ttft)),
        ttft_p95_ms=float(np.percentile(batch_ttft, 95)),
        e2e_p50_ms=float(np.median(batch_e2e)),
        e2e_p95_ms=float(np.percentile(batch_e2e, 95)),
        amortized_ms_per_page=float(total_ms / len(rows)),
        peak_mib=float(torch.cuda.max_memory_allocated() / 2**20),
    )
    return row, rows


def run_scene(scene):
    print(f"[Exp5] Preparing {scene} ...", flush=True)
    _, test, notes, _, _ = prepare(scene, training=False)
    pages = test[:N_PAGES]
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = tok.pad_token_id
    g = Grammar(tok)
    prompt = Prompt(tok)
    items = build_inputs(pages, notes, prompt)
    n_decoded = sum(it[3] == "" for it in items)
    print(f"[Exp5-{scene}] Prepared {len(items)} pages ({n_decoded} need decode).", flush=True)

    adapter_path = str(ADAPTERS[scene])
    assert (ADAPTERS[scene] / "adapter_model.safetensors").exists(), adapter_path

    base = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float16, attn_implementation="sdpa", local_files_only=True
    ).eval().requires_grad_(False).cuda()
    model = PeftModel.from_pretrained(base, adapter_path).eval().requires_grad_(False)

    out_rows = []
    # 1. unmerged_bs1
    r_unmerged, preds_unmerged = bench_mode(
        model, tok, g, items, 1, pad_id, "unmerged_bs1", scene
    )
    base_p95 = r_unmerged["e2e_p95_ms"]
    r_unmerged["speedup_vs_unmerged"] = 1.0
    r_unmerged["ratio_vs_b4_p95"] = r_unmerged["amortized_ms_per_page"] / B4_P95_MS[scene]
    out_rows.append(r_unmerged)
    print(f"[Exp5-{scene}] unmerged_bs1: {r_unmerged}", flush=True)

    # 2. merge_and_unload() -> static merged
    model = model.merge_and_unload().eval().requires_grad_(False)
    r_merged1, preds_merged1 = bench_mode(
        model, tok, g, items, 1, pad_id, "merged_bs1", scene
    )
    r_merged1["speedup_vs_unmerged"] = base_p95 / r_merged1["e2e_p95_ms"]
    r_merged1["ratio_vs_b4_p95"] = r_merged1["amortized_ms_per_page"] / B4_P95_MS[scene]
    out_rows.append(r_merged1)
    print(f"[Exp5-{scene}] merged_bs1: {r_merged1}", flush=True)

    # Sanity check top-10 agreement on first 10 pages
    agree_exact = sum(
        a["order"][:10] == b["order"][:10]
        for a, b in zip(preds_unmerged[:10], preds_merged1[:10])
    )
    agree_set = float(
        np.mean(
            [
                len(set(a["order"][:10]) & set(b["order"][:10]))
                / max(1, min(10, len(a["order"])))
                for a, b in zip(preds_unmerged[:10], preds_merged1[:10])
            ]
        )
    )
    print(
        f"[Exp5-{scene}] unmerged vs merged (first 10): exact={agree_exact}/10, "
        f"set_overlap={agree_set:.4f}",
        flush=True,
    )

    # 3 & 4. Batched static merged decoding (bs=4, 8)
    for bs in (4, 8):
        mode = f"merged_bs{bs}"
        try:
            r_b, _ = bench_mode(model, tok, g, items, bs, pad_id, mode, scene)
            r_b["speedup_vs_unmerged"] = (
                r_unmerged["amortized_ms_per_page"] / r_b["amortized_ms_per_page"]
            )
            r_b["ratio_vs_b4_p95"] = r_b["amortized_ms_per_page"] / B4_P95_MS[scene]
            out_rows.append(r_b)
            print(f"[Exp5-{scene}] {mode}: {r_b}", flush=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            out_rows.append(
                dict(
                    scene=scene,
                    mode=mode,
                    status="oom",
                    batch_size=bs,
                    n_pages=0,
                    valid_rate=np.nan,
                    budget_rate=np.nan,
                    ttft_p50_ms=np.nan,
                    ttft_p95_ms=np.nan,
                    e2e_p50_ms=np.nan,
                    e2e_p95_ms=np.nan,
                    amortized_ms_per_page=np.nan,
                    peak_mib=np.nan,
                    speedup_vs_unmerged=np.nan,
                    ratio_vs_b4_p95=np.nan,
                )
            )
            print(f"[Exp5-{scene}] {mode}: OOM recorded gracefully", flush=True)

    del model, base
    gc.collect()
    torch.cuda.empty_cache()
    return out_rows, dict(
        scene=scene, exact_top10_first10=agree_exact, set_overlap_first10=agree_set
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    checks = []
    for scene in ("search", "rec"):
        rows, chk = run_scene(scene)
        all_rows.extend(rows)
        checks.append(chk)
    pd.DataFrame(all_rows).to_csv(OUT / "exp5_gen_latency.csv", index=False)
    (OUT / "agreement.json").write_text(json.dumps(checks, indent=2))
    (OUT / "exp5.done").touch()
    print("[Exp5] DONE", flush=True)


if __name__ == "__main__":
    main()
