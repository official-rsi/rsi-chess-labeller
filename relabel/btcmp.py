#!/usr/bin/env python3
"""btcmp.py GAMES VALUES    how far the scores in GAMES lie from the values of a network

GAMES holds the published scores (bptool games), VALUES comes from "lc0 relabel". If both were made
by the same network, the score is a rising function of Q. Printed is the scatter around this
function: for all positions, and for those with castling rights, en passant, repetitions, a long
50-move counter, for both sides to move and by ply.
"""

import sys

import numpy as np

g = np.fromfile(sys.argv[1], dtype=np.uint8)
L = np.fromfile(
    sys.argv[2],
    dtype=np.dtype([("g", "<u4"), ("p", "<u2"), ("z", "<u2"), ("q", "<f4"), ("d", "<f4")]),
)
i = 0
H = []
S = []
off = []
b = g.tobytes()
n = len(b)
while i + 47 <= n:
    e = i + 43
    while b[e : e + 4] != b"\0\0\0\0":
        e += 4
    H.append(i)
    k = (e - i - 43) // 4
    off.append(len(S))
    S.extend(np.frombuffer(b, "<i2", 2 * k, i + 43)[1::2].tolist())
    i = e + 4
S = np.array(S, float)
H = np.array(H)
off = np.array(off)
print(len(H), "games", len(S), "positions", len(L), "values")
gi = L["g"].astype(int)
idx = off[gi] + L["p"]
y = S[idx]
q = L["q"].astype(float)
h = H[gi]
stm = (g[h + 32] + L["p"]) % 2
r50 = g[h + 35] + L["p"]
right = g[h + 34]
ep = g[h + 33]
ok = np.abs(y) < 32000
o = np.argsort(q[ok])
qs, ys = q[ok][o], y[ok][o]
w = max(20, len(qs) // 400)
from numpy.lib.stride_tricks import sliding_window_view as V

med = np.array(
    [np.median(ys[max(0, a - w) : a + w + 1]) for a in np.linspace(0, len(ys) - 1, 401).astype(int)]
)
xs = qs[np.linspace(0, len(qs) - 1, 401).astype(int)]
f = np.interp(q, xs, med)
d = np.abs(y - f)
print(
    "sign: correlation of q with the label %.5f (ranks %.6f)"
    % (
        np.corrcoef(np.clip(q[ok], -1, 1), np.tanh(y[ok] / 600))[0, 1],
        np.corrcoef(np.argsort(np.argsort(q[ok])), np.argsort(np.argsort(y[ok])))[0, 1],
    )
)
m = ok & (np.abs(f) < 800)


def row(name, s):
    s = s & m
    if s.sum() > 20:
        print(
            "%-26s %8d positions: label off by median %.2f, 90 %% %.2f, 99 %% %.2f, largest %.0f"
            % (name, s.sum(), *np.percentile(d[s], [50, 90, 99]), d[s].max())
        )


row("all", np.ones(len(q), bool))
row("white to move", stm == 0)
row("black to move", stm == 1)
row("first of a chain", L["p"] == 0)
row("ply 1 to 6 of a chain", (L["p"] > 0) & (L["p"] < 7))
row("ply 7 to 30", (L["p"] > 6) & (L["p"] < 31))
row("ply 31 and more", L["p"] > 30)
row("castling rights at start", right > 0)
row("no rights at start", right == 0)
row("en passant, first", (ep > 0) & (L["p"] == 0))
row("50-move count maybe > 30", r50 > 30)
print(
    "q -> label:",
    " ".join(
        "%.2f:%.0f" % (x, np.interp(x, xs, med))
        for x in (-0.95, -0.8, -0.6, -0.4, -0.2, -0.1, 0, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95)
    ),
)
