import numpy as np
import pandas as pd
import torch
from data import E1, save
from multimodal import past


def attach(ds, idx, root):
    raw = pd.read_parquet(E1[ds.scene] / "train.parquet")
    pages = ds.df.drop_duplicates("qid")
    assert (
        raw[["user", "start", "end", "pid", "y"]].notna().all().all()
        and raw.start.le(raw.end).all()
    )
    assert pages.start.notna().all()
    ids = past(raw, pages)
    rows = (
        idx.row.reindex(ids.ravel())
        .fillna(0)
        .to_numpy(dtype="int64")
        .reshape(ids.shape)
    )
    ok = idx.valid.reindex(ids.ravel(), fill_value=False).to_numpy(dtype=bool).reshape(
        ids.shape
    ) & (ids >= 0)
    ds.hlen = (ids >= 0).sum(1)
    ds.hrows = torch.as_tensor(rows, device="cuda")
    ds.hvalid = torch.as_tensor(ok, device="cuda")
    save(
        root / "history.json",
        dict(
            clicks=int(ds.hlen.sum()),
            usable=int(ok.sum()),
            pages_with_history=int(ok.any(1).sum()),
        ),
    )
    if ds.scene == "rec" and not ok.any():
        raise ValueError("empty visual history")
