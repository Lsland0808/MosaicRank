import hashlib, json, math, os, sqlite3, sys, time
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from train_lora import Adapter, ROOTOUT, G0, space, metric
from prepare_inputs import ROOT, prepare, sample, bootstrap
from evaluate_sft import report, readparts
import queue_g0 as g
from g4_pairs import pair, utility

OUT = ROOT / "e3-g4/qwen25-3b-v1"
G1 = ROOTOUT / "g1-search/fp16"
SOURCE = G1 / "best"
g.OUT = OUT


def logp(eng, item):
    ids, answers = item
    return torch.stack([-eng.loss((ids, a, None)) * len(a) for a in answers])


def objective(policy, ref):
    delta = policy - ref
    return -F.logsigmoid(0.1 * (delta[0] - delta[1]))


SHORT_OUT = ROOT / "e3-g4-short/qwen25-3b-v1"
STEPS = (100, 200, 400)
RESUME_STEPS = range(100, STEPS[-1] + 1, 100)


def learning_rate(step, total):
    warm = math.ceil(total * 0.05)
    return (
        5e-6
        * min((step + 1) / warm, 1)
        * (0.5 + 0.5 * math.cos(math.pi * max(0, step - warm) / max(1, total - warm)))
    )


def select_step(scores):
    if set(scores) != set(STEPS) or not all(map(math.isfinite, scores.values())):
        raise ValueError("missing or invalid validation scores")
    return max(STEPS, key=lambda k: scores[k])


def restore_step(d, step):
    if step not in RESUME_STEPS:
        raise ValueError("unexpected short checkpoint")
    for k in STEPS:
        if (
            k <= step
            and not (d / f"step-{k:04}" / "adapter/adapter_model.safetensors").is_file()
        ):
            raise RuntimeError(f"missing adapter at {k}")
    return step


def learn(eng, ref, items, d, smoke, short=False):
    d.mkdir(exist_ok=True)
    params = eng.params()
    opt = torch.optim.AdamW(params, lr=5e-6)
    total = math.ceil(len(items) / 16)
    scaler = torch.amp.GradScaler("cuda", init_scale=16.0)
    path = d / "resume.pt"

    def reload():
        ck = torch.load(path, map_location="cpu", weights_only=True)
        set_peft_model_state_dict(eng.model, ck["weights"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scale"])
        return ck["step"]

    start = reload() if path.exists() and not smoke else 0
    if short:
        assert total == 1323
        if start:
            restore_step(d, start)
    stop = STEPS[-1] if short else total
    eng.model.train()
    for m in eng.model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    db = sqlite3.connect(d / "reference.sqlite")
    db.execute("create table if not exists cache (key text primary key, a real,b real)")
    if smoke:
        with torch.no_grad():
            initial = logp(ref, items[0]).clone()
    before = params[1].detach().clone()
    begin = time.monotonic()
    for step in range(start, stop):
        batch = items[step * 16 : step * 16 + 16]
        refs = []
        with torch.no_grad():
            for item in batch:
                key = hashlib.sha256(json.dumps(item).encode()).hexdigest()
                row = db.execute("select a,b from cache where key=?", (key,)).fetchone()
                if row is None:
                    row = logp(ref, item).tolist()
                    db.execute("insert into cache values(?,?,?)", (key, *row))
                refs.append(torch.tensor(row, device="cuda"))
        db.commit()
        lr = learning_rate(step, total)
        opt.param_groups[0]["lr"] = lr
        for attempt in range(8):
            opt.zero_grad(set_to_none=True)
            losses = []
            for item, r in zip(batch, refs):
                loss = objective(logp(eng, item), r)
                if not torch.isfinite(loss):
                    raise FloatingPointError("loss")
                losses.append(loss.item())
                scaler.scale(loss / len(batch)).backward()
            if step == 0:
                assert abs(np.mean(losses) - math.log(2)) < 0.005, losses
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            old = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old and torch.isfinite(norm):
                break
        else:
            raise FloatingPointError("gradient overflow")
        g.stage(
            "smoke-update" if smoke else "update",
            group=d.parent.name if smoke else d.name,
            step=step + 1,
            total=stop,
            loss=float(np.mean(losses)),
            grad=norm.item(),
            seconds=time.monotonic() - begin,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        if short and step + 1 in STEPS:
            space()
            folder = d / f"step-{step+1:04}"
            folder.mkdir(exist_ok=True)
            eng.dump(folder / "adapter")
        interval = 100 if short else 200
        if (step + 1) % interval == 0 or step + 1 == stop:
            space()
            tmp = d / "resume.tmp"
            torch.save(
                dict(
                    step=step + 1,
                    weights=get_peft_model_state_dict(eng.model),
                    opt=opt.state_dict(),
                    scale=scaler.state_dict(),
                ),
                tmp,
            )
            tmp.replace(path)
    db.close()
    if smoke:
        assert not torch.equal(params[1], before) and reload() == 4
        with torch.no_grad():
            assert torch.allclose(logp(ref, items[0]), initial, atol=0.001)
    eng.model.eval()


def auxiliary(rows, labels):
    out = []
    for r in rows:
        gain, discount, _, valid = utility(labels[r["qid"]])
        v = discount @ gain[r["order"][:10]]
        v[~valid] = np.nan
        out.append(v[1:])
    return np.array(out)


def main(kind):
    short = kind == "A-short"
    if short:
        kind = "A"
    d = SHORT_OUT if short else OUT / kind
    g.OUT = SHORT_OUT if short else OUT
    assert (
        kind in ("A", "B")
        and os.environ["CUDA_VISIBLE_DEVICES"].isdigit()
        and torch.cuda.device_count() == 1
    )
    d.mkdir(exist_ok=True)
    g.stage("prepare", group=kind)
    space()
    settings = json.loads((G0 / "search/prompt_config.json").read_text())
    g.frozen(
        d / "config.json",
        dict(
            g0=settings,
            kind=kind,
            source=hashlib.sha256(
                (SOURCE / "adapter_model.safetensors").read_bytes()
            ).hexdigest(),
        ),
    )
    original = OUT / "A"
    if short:
        assert (original / "complete").is_file()
        assert json.loads((d / "config.json").read_text()) == json.loads(
            (original / "config.json").read_text()
        )
        g.frozen(
            d / "schedule.json",
            dict(steps=list(STEPS), total=1323, seed=2026, beta=0.1, lr=5e-6),
        )
    (val, test, train), notes, df, meta = prepare("search", training=True)
    assert len(train) == 21270 and meta["upstream"] == settings["upstream"]
    audit = pd.read_parquet(
        ROOT / "e2-mt/mt-joint-v1/audit/search/data.parquet"
    ).sort_values(["qid", "idx"])
    assert np.array_equal(audit.candidate_id, df.candidate_id) and np.array_equal(
        audit.y, df.y
    )
    labels = {
        q: f[["y", "engage", "normalized"]].to_numpy(dtype=float, na_value=np.nan)
        for q, f in audit.groupby("qid")
    }
    torch.manual_seed(2026)
    eng = Adapter("continued", False, settings["backend"], SOURCE)
    limit = settings["timeout_s"]
    if not (d / "trained").exists():
        ref = Adapter("continued", False, settings["backend"], SOURCE)
        ref.model.requires_grad_(False).eval()
        pages = [train[i] for i in np.random.default_rng(2026).permutation(len(train))]
        items = []
        for p in pages:
            item = pair(p, labels[p["qid"]], kind, notes, eng.prompt)
            if item:
                items.append(item)
            if len(items) == 64 and not (d / "smoke.done").exists():
                learn(eng, ref, items, d / "smoke", True)
                rows = g.run_parts(
                    eng,
                    d / "smoke" / "validation",
                    "main",
                    sample(val, 32),
                    notes,
                    limit,
                    kind,
                )
                assert sum(r["route"] == "ok" for r in rows) >= 31 and all(
                    r["route"] in ("ok", "single", "budget") for r in rows
                )
                eng.load(SOURCE)
                g.save(d / "smoke.done", dict(ok=sum(r["route"] == "ok" for r in rows)))
                g.stage("building-pairs", group=kind)
        assert len(items) >= 64
        g.frozen(
            d / "coverage.json",
            dict(
                pairs=len(items),
                skipped=len(train) - len(items),
                digest=hashlib.sha256(json.dumps(items).encode()).hexdigest(),
            ),
        )
        if short:
            coverage = json.loads((d / "coverage.json").read_text())
            assert coverage["pairs"] == 21155 and coverage == json.loads(
                (original / "coverage.json").read_text()
            )
        learn(eng, ref, items, d, False, short)
        if not short:
            eng.dump(d / "best")
        (d / "trained").touch()
        del ref, items
        torch.cuda.empty_cache()
    eng.model.eval()
    refs = {"G1": G1 / "test"}
    tag = "G4-" + kind
    selection = {}
    if short:
        assert len(val) == 3566 and len(test) == 6192
        scores = {}
        for k in STEPS:
            folder = d / f"step-{k:04}"
            eng.load(folder / "adapter")
            g.stage("validation", checkpoint=k)
            rows = g.run_parts(
                eng, folder / "validation", "main", val, notes, limit, f"A-short-{k}"
            )
            metrics = metric(df, rows)
            g.save(folder / "validation.json", metrics)
            scores[k] = metrics["NDCG@10"]
        best = select_step(scores)
        selection = dict(step=best, validation={str(k): v for k, v in scores.items()})
        for name, path in [("G1", G1), ("G4-A", original)]:
            selection["validation"][name] = json.loads(
                (path / "validation.json").read_text()
            )["NDCG@10"]
        g.frozen(d / "selected.json", selection)
        eng.load(d / f"step-{best:04}" / "adapter")
        tag = f"G4-A-{best}"
        refs["G4-A"] = original / "test"
    else:
        eng.load(d / "best")
        g.stage("validation", group=kind)
        rows = g.run_parts(eng, d / "validation", "main", val, notes, limit, kind)
        g.save(d / "validation.json", metric(df, rows))
    g.stage("test", group=tag)
    rows = g.run_parts(
        eng, d / "test", "main", test, notes, limit, tag if short else kind
    )
    g.save(d / "test.json", metric(df, rows))
    md = report("search", d, tag, references=refs)
    if short:
        (d / "summary.csv").write_bytes((d / "generation_summary.csv").read_bytes())
        md += (
            "\nValidation NDCG@10\n```json\n"
            + json.dumps(selection, indent=2)
            + "\n```\n"
        )
    base = readparts(G1 / "test")
    assert [r["qid"] for r in rows] == [r["qid"] for r in base]
    a, b = auxiliary(rows, labels), auxiliary(base, labels)
    stats = {"click_delta": metric(df, rows)["NDCG@10"] - metric(df, base)["NDCG@10"]}
    stats["guardrail"] = bool(stats["click_delta"] >= -0.005)
    for j, key in enumerate(["engage", "normalized_dwell"]):
        mask = np.isfinite(a[:, j]) & np.isfinite(b[:, j])
        delta = (a[mask, j] - b[mask, j])[:, None]
        lo, hi = bootstrap(delta, 10000)
        stats[key] = dict(
            n=len(delta),
            g4=float(a[mask, j].mean()),
            g1=float(b[mask, j].mean()),
            low=float(lo[0]),
            high=float(hi[0]),
        )
    g.save(d / "guardrails.json", stats)
    (d / "report.md").write_text(
        md + "\n```json\n" + json.dumps(stats, indent=2) + "\n```\n"
    )
    (d / "complete").touch()


if __name__ == "__main__":
    main(sys.argv[1])
