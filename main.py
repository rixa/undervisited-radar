#!/usr/bin/env python3
"""Undervisited Radar forecaster.

Reads one JSON snapshot of Roblox game records per input file and writes a
ranked shortlist (at most 10 ids) of games under 25,000 total visits that are
most likely to pass 100,000 visits within 30 days.

Model: 50/50 ensemble of a logistic regression and a small gradient-boosted
tree ensemble, fitted offline on the competition's 12 public practice
snapshots (weights in model.json). Features describe each game's recent
daily-visit trajectory (level, growth, spike shape), its staying-power
signals (favorites ratio, session length), its age, a mechanistic 30-day
projection, and the snapshot-wide platform drift. The drift also detects
"nothing broke out" weeks, which are answered with an empty list. The list
length is chosen greedily to maximize the expected contest score.

Input/output: every *.in file in $INPUT_DIR (default /input) is answered
with a same-stem *.out file in $OUTPUT_DIR (default /output). With file
arguments, argv[1] is the input and argv[2] the output.
"""

import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "model.json"), encoding="utf-8") as fh:
    MODEL = json.load(fh)
KEYS = MODEL["keys"]
W_DISCOUNT = [1.0 / math.log2(i + 2) for i in range(10)]
EMPTY_DRIFT = -0.007
AGE_LIMIT = 60


def slope_log(dv):
    n = len(dv)
    if n < 2:
        return 0.0
    xs = list(range(n))
    ys = [math.log(v + 1) for v in dv]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def features(g, drift):
    dv = g.get("daily_visits") or [0]
    n = len(dv)
    first = next((i for i, v in enumerate(dv) if v > 0), n)
    tdv = dv[first:]
    last3 = sum(dv[-3:]) / len(dv[-3:])
    last1 = dv[-1]
    g_tail = slope_log(tdv[-10:]) if len(tdv) >= 3 else 0.0
    g_tail = max(-0.4, min(0.5, g_tail))
    prev3 = sum(dv[-6:-3]) / 3 if n >= 6 else last3
    g_rec = max(-0.5, min(0.5, math.log((last3 + 1) / (prev3 + 1)) / 3))
    visits = g.get("visits", 0)
    fav = g.get("favorites", 0) / max(1, visits)
    sess = g.get("avg_session_min", 0.0)
    age = max(1, g.get("days_since_release", 1))
    spike = max(dv) / max(1.0, last3)
    horizon = max(0.0, min(30.0, 6 + 90 * fav + 0.55 * sess))
    gr = max(-0.2, min(0.35, 0.5 * g_tail + 0.5 * g_rec))
    total = float(visits)
    cur = max(last3, 1.0)
    for t in range(30):
        if t < horizon:
            cur *= math.exp(gr + drift * 0.5)
        total += cur
    first7 = sum(dv[:7]) / len(dv[:7])
    sust = sum(1 for v in dv[-7:] if v > first7) / len(dv[-7:])
    need = (100000 - visits) / 30.0 / max(1.0, last3)
    return {
        "log_last3": math.log1p(last3),
        "log_last1": math.log1p(last1),
        "log_vis": math.log1p(visits),
        "g_tail": g_tail,
        "g_rec": g_rec,
        "fav": fav,
        "sess": sess,
        "log_age": math.log(age),
        "young": 1.0 if age <= 7 else 0.0,
        "tail_len": len(tdv),
        "spike": min(spike, 10.0),
        "last_ratio": last1 / max(1.0, last3),
        "log_proj": math.log(max(total, 1.0)),
        "drift": drift,
        "sust": sust,
        "log_need": math.log(max(need, 0.01)),
        "l3_x_g": math.log1p(last3) * g_tail,
        "min3": min(dv[-3:]) / max(1.0, last3),
        "close25k": visits / 25000.0,
        "growth_abs": math.log1p(max(0.0, last3 - first7)),
        "fav_abs": math.log1p(g.get("favorites", 0)),
        "fav_x_g": fav * g_tail * 10,
        "sess_x_g": sess * g_tail,
        "age60": 1.0 if age > 60 else 0.0,
    }


def predict(f):
    x = [f[k] for k in KEYS]
    z = MODEL["lr_b"] + sum(
        MODEL["lr_w"][j] * ((x[j] - MODEL["lr_mu"][j]) / MODEL["lr_sd"][j])
        for j in range(len(KEYS))
    )
    p_lr = 1.0 / (1.0 + math.exp(-z))
    xn = [(x[j] - MODEL["gb_mu"][j]) / MODEL["gb_sd"][j] for j in range(len(KEYS))]
    score = MODEL["gb_b0"]
    for feats_, thrs, left, right, vals in MODEL["trees"]:
        node = 0
        while feats_[node] >= 0:
            node = left[node] if xn[feats_[node]] <= thrs[node] else right[node]
        score += MODEL["gb_lr"] * vals[node]
    p_gb = 1.0 / (1.0 + math.exp(-score))
    return 0.5 * p_lr + 0.5 * p_gb


def greedy_k(probs, et_min=0.5):
    expected = sum(probs)
    if expected < et_min:
        return 0
    denom_n = min(10, max(1, round(expected)))
    best_k, best_v = 0, -1.0
    for k in range(1, min(10, len(probs)) + 1):
        gain = sum(probs[i] * W_DISCOUNT[i] for i in range(k))
        den = sum(W_DISCOUNT[: max(k, denom_n)])
        v = gain / den
        if v > best_v:
            best_v, best_k = v, k
    return best_k


def answer(snapshot):
    games = snapshot.get("games") or []
    slopes = [
        slope_log(g.get("daily_visits") or [0])
        for g in games
        if sum(g.get("daily_visits") or [0]) >= 280
    ]
    drift = statistics.median(slopes) if slopes else 0.0
    if drift <= EMPTY_DRIFT:
        return []
    rows = []
    for g in games:
        if g.get("visits", 0) >= 25000:
            continue
        if g.get("days_since_release", 1) > AGE_LIMIT:
            continue
        rows.append((g["id"], predict(features(g, drift))))
    rows.sort(key=lambda r: (-r[1], r[0]))
    k = greedy_k([p for _, p in rows])
    return [gid for gid, _ in rows[:k]]


def run_file(in_path, out_path):
    with open(in_path, encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = answer(snapshot)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


def main(argv):
    if len(argv) >= 2:
        out = argv[2] if len(argv) >= 3 else argv[1].rsplit(".", 1)[0] + ".out"
        run_file(argv[1], out)
        return 0
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR") or os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            run_file(
                os.path.join(in_dir, name),
                os.path.join(out_dir, name[: -len(".in")] + ".out"),
            )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
