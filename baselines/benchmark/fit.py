from inputs import *
from rankers import Ranker, batch, ORDERED
from personalization import objective
from protocol import Pages


def folder(root, name, seed):
    return root / "fits" / f"{name}-{seed}"


def make(root, d, name, seed):
    model = Ranker(d.x.shape[1], name)
    if name == "PRM":
        user = Ranker(d.x.shape[1], "User")
        user.load_state_dict(
            torch.load(
                folder(root, "User", seed) / "best.pt",
                weights_only=True,
                map_location="cpu",
            )
        )
        model.interact.pretrained = user.requires_grad_(False).eval()
    return model.cuda()


@torch.inference_mode()
def predict(model, d, split, limit=None, shuffle=None):
    model.eval()
    ids = getattr(d, split)[:limit]
    arr = []
    for i in range(0, len(ids), 32):
        group = ids[i : i + 32]
        perm = None
        if shuffle is not None:
            perm = permutation(d, group, shuffle)
        z, a, _, mask, _, _ = batch(model, d, group, perm)
        arr.append(torch.cat([z[..., None], a.sigmoid()], -1)[~mask].cpu().numpy())
    pred = np.concatenate(arr)
    assert np.isfinite(pred).all()
    p = d.frame[split][["qid", "candidate_id"]].iloc[: len(pred)].copy()
    p[["score", "p_engage", "p_dwell"]] = pred
    return p.reset_index(drop=True)


def restore(path, model, opt):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    torch.set_rng_state(ck["cpu"])
    torch.cuda.set_rng_state(ck["gpu"])
    return ck


def fit(root, d, name, seed, smoke=False):
    path = root / "smoke" / name if smoke else folder(root, name, seed)
    path.mkdir(parents=True, exist_ok=True)
    freeze(
        path / "config.json",
        dict(
            name=name,
            seed=seed,
            manifest=digest(root / "manifest.json"),
            epochs=30,
            batch=64,
            lr=0.001,
            patience=5,
        ),
    )
    if (path / "trained").exists():
        return
    torch.manual_seed(seed)
    model = make(root, d, name, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    last = path / "last.pt"
    state = (
        restore(last, model, opt)
        if last.exists()
        else dict(epoch=-1, best=-np.inf, picked=-1, elapsed=0.0)
    )
    ids = d.train

    torch.cuda.reset_peak_memory_stats()
    for epoch in range(state["epoch"] + 1, 1 if smoke else 30):
        if epoch - state["picked"] > 5:
            break
        start = time.monotonic()
        torch.manual_seed(seed + epoch)
        model.train()
        order = np.random.default_rng([seed, epoch, d.sid]).permutation(ids)
        if smoke:
            order = order[:128]
        for i in range(0, len(order), 64):
            opt.zero_grad(set_to_none=True)
            group = order[i : i + 64]
            micro = max(1, min(64, 4096 // int(d.lengths[group].max())))
            total = 0
            for j in range(0, len(group), micro):
                part = group[j : j + micro]
                value = (
                    objective(name, d.scene, *batch(model, d, part))
                    * len(part)
                    / len(group)
                )
                if not torch.isfinite(value):
                    raise ValueError("nonfinite loss")
                value.backward()
                total = total + value.detach()
            value = total
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if i == 0:
                first = float(value.detach())
        p = predict(model, d, "val", 64 if smoke else None)
        val = float(
            (Pages(d.frame["val"].iloc[: len(p)]) if smoke else d.pages["val"])
            .ndcg(p.score.values)
            .mean()
        )
        if val > state["best"]:
            state.update(best=val, picked=epoch)
            save(path / "best.pt", model.state_dict())
        state.update(epoch=epoch, elapsed=state["elapsed"] + time.monotonic() - start)
        save(
            last,
            dict(
                **state,
                model=model.state_dict(),
                opt=opt.state_dict(),
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state(),
            ),
        )
        stage(
            root,
            "smoke" if smoke else "training",
            model=name,
            seed=seed,
            epoch=epoch + 1,
            first_loss=first,
            val=val,
        )
        with (path / "train.log").open("a") as f:
            print(epoch, first, val, state["best"], file=f)
    if smoke:
        assert restore(last, model, opt)["epoch"] == 0
    model.load_state_dict(torch.load(path / "best.pt", weights_only=True))
    predict(model, d, "val", 64 if smoke else None).to_parquet(
        path / "val.parquet", index=False
    )
    save(
        path / "metrics.json",
        {
            **{k: state[k] for k in ["best", "epoch", "picked", "elapsed"]},
            "pages": len(ids),
            "params": sum(p.numel() for p in model.parameters()),
            "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        },
    )
    (path / "trained").touch()


@torch.inference_mode()
def test(root, d, name, seed):
    path = folder(root, name, seed)
    if not (path / "complete").exists():
        model = make(root, d, name, seed)
        model.load_state_dict(torch.load(path / "best.pt", weights_only=True))
        model.eval()
        for i in range(5):
            batch(model, d, d.test[i : i + 1])
        torch.cuda.synchronize()
        times = []
        for i in range(100):
            start = time.perf_counter()
            batch(model, d, d.test[i : i + 1])
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - start))
        start = time.perf_counter()
        pred = predict(model, d, "test")
        seconds = time.perf_counter() - start
        pred.to_parquet(path / "test.parquet", index=False)
        save(
            path / "speed.json",
            dict(
                p50_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times, 95)),
                qps=len(d.test) / seconds,
            ),
        )
        if name in ORDERED:
            for key in [1001, 1002, 1003]:
                np.save(
                    path / f"input-{key}.npy",
                    predict(model, d, "test", shuffle=key).score.values,
                )
        (path / "complete").touch()
    return pd.read_parquet(path / "test.parquet")


def permutation(d, group, key):
    lengths = d.lengths[group]
    order = np.tile(np.arange(lengths.max()), (len(group), 1))
    rng = np.random.default_rng([key, int(group[0])])
    for i, (start, n) in enumerate(zip(d.starts[group], lengths)):
        base = d.df.base.values[start : start + n]
        order[i, :n] = np.lexsort((rng.random(n), -base))
    return torch.as_tensor(order, device=d.x.device)


@torch.inference_mode()
def teachers(root, d, seed):
    ids = d.train
    for j, name in enumerate(["Text", "Vision"]):
        model = make(root, d, name, seed)
        model.load_state_dict(
            torch.load(folder(root, name, seed) / "best.pt", weights_only=True)
        )
        model.eval()
        for i in range(0, len(ids), 32):
            group = ids[i : i + 32]
            z, _, _, m, _, _ = batch(model, d, group)
            ix = d.starts[group, None] + np.arange(z.size(1))
            d.teachers[ix[~m.cpu().numpy()], j] = z[~m]
    assert torch.isfinite(d.teachers).all()
