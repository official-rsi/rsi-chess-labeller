# Iteration 1: BT6 labels for the networks of version 13

[Front page](README.md) · [Contributing guidelines](CONTRIBUTING.md) · [The networks that learned from the labels](https://github.com/official-rsi/rsi-chess-trainer/blob/main/.github/it1.md)

[`main`](https://github.com/official-rsi/rsi-chess-labeller/tree/main) is lc0 [`ee70687`](https://github.com/LeelaChessZero/lc0/commit/ee70687b9e3182b38944523d75a2e156df55b498) (31 December 2026) with the mode `lc0 relabel` and [the tools around it](../relabel). The branch [`it1-commits`](https://github.com/official-rsi/rsi-chess-labeller/commits/it1-commits) has the same on the code that made the labels: [Kovax007's branch `lc0ex-bt6-native`](https://github.com/Kovax007/lc0/tree/lc0ex-bt6-native). **Use `it1-commits` for BT6:** its backend `lc0ex-cuda` is what makes this network fast.

## Result

| Labels | Positions | Where |
| --- | --- | --- |
| MontyValue7, whole games with their history | 9,127,618,302 | [Hugging Face](https://huggingface.co/datasets/Viren6/MontyValue7_BT6): binpack files, and the raw Q and D of every position |
| Long games of Fishtest, positions out of search trees | more than 0.3 billion | Not public |

The first 102 million labels of MontyValue7 were tested in training: networks that learned from them, too, played **+4.5 ± 3.3** normalised Elo better (95 %) than networks that did not, in games with one thread and 25,000 nodes a move. Version 13's networks learned from a part of the 9.1 billion.

## How a label is made

1. The whole game is set up, and every chosen position goes to the network with up to eight positions before it, as in lc0's own search.
2. The network is `BT6-1024x24x32h-swa-7000000` ([download](https://data.lczero.org/files/networks/contrib/BT6/), sha256 `a6e4e1d730001d1657a3963f3619a687aa94040496fde9686badcee0053fd5bc`), with the value head `winner`, in FP16. One evaluation, no search.
3. The value Q (win minus loss, side to move) becomes a score on the scale of the public BT6 labels. That is lc0's own formula for centipawns: 660.6 · Q / (1 − 0.9751875 · Q¹⁰).

## How we know that the labels are right

Positions of test80-2024-01 that have a public BT6 label were labelled again. Distance to the public label, in its own points:

| | half below | 90 % below | 99 % below | largest |
| --- | --- | --- | --- | --- |
| **FP16, whole games with history** (158,859 positions) | 0.12 | 1.01 | 3.82 | 36 |
| FP16, positions out of search trees, which have no history (60,000) | 0.29 | 1.63 | 5.37 | 48 |
| INT8, whole games | 1.00 | 11.8 | 42 | 2,840 |
| FP16, the same games without their history | 1.11 | 51 | 236 | 14,930 |

So the public labels were made in high precision and with real history, and ours are the same. INT8 is too noisy for labels. The last row shows that a missing history would have been noticed.

**Speed:** 6,200 to 6,500 positions a second on one RTX 5090, about 50,000 on eight.

## What is new

| Change | In a sentence |
| --- | --- |
| [The mode `relabel`](https://github.com/official-rsi/rsi-chess-labeller/commit/3fd11c61bb2af50dee7cdb9a1733950b2718f203) | Values of a network for whole games, one program for each GPU on a shared folder of work. For lc0 itself there is [a smaller form that reads PGN files](https://github.com/official-rsi/rsi-chess-labeller/pull/3) |
| [The tools](https://github.com/official-rsi/rsi-chess-labeller/commit/5cfa2449bb5ef5944c59c043acbe42c48c997947) | From the trainer's binpack files to games and back, and the comparison with public labels |

## What to look out for

- **History counts.** A label without the earlier moves is another label: see the last row of the table.
- **The trainer's loader drops most positions of such files** (random skipping, results that do not fit the score, early plies). Choose the positions before you label them, and switch these filters off for the files.
- **More weight on few labels hurts.** A weight of 8 instead of 3 cost 24 ± 11 normalised Elo (95 %) with 34 million labels and 8 ± 11 with 102 million: the networks learn them by heart.
- **Three of the 32 files of MontyValue7** (09, 19 and 29) hold Chess960 games. The binpack format cannot hold them, they are left out.

## How it was checked

- The mode gives the same values on today's lc0, on the base of the labels and in the PGN form: 458 positions of 8 games, largest difference 0.000003.
- The PGN form gives the value that `go nodes 1` prints, for all 458 positions.
- lc0's own tests pass with the three proposals.

## Make your own

[`relabel/README.md`](../relabel/README.md) has the commands, from a binpack file to a binpack file with new scores.
