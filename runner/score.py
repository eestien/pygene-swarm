"""Scoring: mean of stop-F1 and exact-F1.

A gene is (start, end, strand), 1-based inclusive, start < end.
stop key:  ('+', end) for '+' genes, ('-', start) for '-' genes.
exact key: (start, end, strand).
"""


def load_truth(tsv_path):
    out = []
    for line in open(tsv_path):
        s, e, strand = line.split()
        out.append((int(s), int(e), strand))
    return out


def stop_key(g):
    return (g[2], g[1]) if g[2] == "+" else (g[2], g[0])


def _f1(pred, true):
    tp = len(pred & true)
    if not pred or not true or not tp:
        return 0.0, tp
    p, r = tp / len(pred), tp / len(true)
    return 2 * p * r / (p + r), tp


def score(pred, truth):
    pred = [tuple(g[:3]) for g in pred]
    ps, ts = {stop_key(g) for g in pred}, {stop_key(g) for g in truth}
    pe, te = set(pred), set(truth)
    stop_f1, stop_tp = _f1(ps, ts)
    exact_f1, exact_tp = _f1(pe, te)
    return {"score": round((stop_f1 + exact_f1) / 2, 4), "stop_f1": round(stop_f1, 4),
            "exact_f1": round(exact_f1, 4), "n_pred": len(pe), "n_true": len(te),
            "stop_tp": stop_tp, "exact_tp": exact_tp}


def breakdown(pred, truth):
    """Diagnostics for agents: where the errors are (dev genome only)."""
    true_by_stop = {stop_key(g): g for g in truth}
    pred_by_stop = {stop_key(tuple(g[:3])): tuple(g[:3]) for g in pred}
    upstream = downstream = right = 0
    for k, p in pred_by_stop.items():
        t = true_by_stop.get(k)
        if not t:
            continue
        plen, tlen = p[1] - p[0], t[1] - t[0]
        if plen == tlen:
            right += 1
        elif plen > tlen:
            upstream += 1
        else:
            downstream += 1
    fp = [p for k, p in pred_by_stop.items() if k not in true_by_stop]
    fn = [t for k, t in true_by_stop.items() if k not in pred_by_stop]
    short = lambda gs, lim: sum(1 for g in gs if g[1] - g[0] + 1 < lim)  # noqa: E731
    return {"stop_found_start_right": right, "stop_found_start_too_far_upstream": upstream,
            "stop_found_start_too_far_downstream": downstream,
            "false_genes": len(fp), "false_genes_shorter_than_300nt": short(fp, 300),
            "missed_genes": len(fn), "missed_genes_shorter_than_300nt": short(fn, 300)}
