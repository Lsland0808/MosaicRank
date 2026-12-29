import numpy as np
from fallback import restore


def utility(labels):
    # Missing observations contribute no gain. Omit objectives without an ideal DCG.
    y = np.nan_to_num(np.asarray(labels, float), nan=0.0)
    discount = 1 / np.log2(np.arange(min(10, len(y))) + 2)
    ideal = discount @ np.sort(y, axis=0)[::-1][:10]
    gain = y / np.where(ideal > 0, ideal, 1)
    w = np.array([0.7, 0.2, 0.1]) * (ideal > 0)
    return gain, discount, w / max(w.sum(), 1e-12), ideal > 0


def preference(page, labels, kind):
    up = page["up"]
    gain, discount, w, _ = utility(labels)
    joint = gain @ w
    score = gain[:, 0] if kind == "A" else joint
    rng = np.random.default_rng([2026, page["qid"], 4])
    orders = [sorted(up, key=lambda i: -v[i]) for v in (gain[:, 0], joint)]
    orders += [up] + [rng.permutation(up).tolist() for _ in range(4)]
    values = {tuple(o[:10]): float(discount @ score[o[:10]]) for o in orders}
    hi, lo = max(values, key=values.get), min(values, key=values.get)
    if values[hi] - values[lo] > 1e-10:
        return hi, lo


def pair(page, labels, kind, notes, prompt):
    orders = preference(page, labels, kind)
    if not orders:
        return
    display = (
        np.random.default_rng([2026, page["qid"], 1])
        .permutation(len(page["pid"]))
        .tolist()
    )
    ids, _ = prompt.build(page, display, notes, True)
    if not ids or len(ids) > 4096:
        return
    answers = []
    for order in orders:
        raw = ",".join(f"c{display.index(i)+1:03}" for i in order)
        assert restore(raw, display, page["up"])[0][: len(order)] == list(order)
        ans = prompt.tok.encode(raw, add_special_tokens=False) + [
            prompt.tok.eos_token_id
        ]
        assert len(ans) <= 64
        answers.append(ans)
    return ids, answers
