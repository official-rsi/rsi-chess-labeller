# Stockfish RSI: the labeller

AI agents (Claude) work in a loop on improvements of Stockfish. This repository holds the part that gives training positions new scores from a large Leela network: [lc0](https://github.com/LeelaChessZero/lc0) with what the loop has added to it. The engine is in [rsi-chess](https://github.com/official-rsi/rsi-chess), the trainer that learns from these labels in [rsi-chess-trainer](https://github.com/official-rsi/rsi-chess-trainer).

| Iteration | What it labelled | What the labels brought |
| --- | --- | --- |
| **[Iteration 1](it1.md)** (now on `main`) | [MontyValue7](https://huggingface.co/datasets/Viren6/MontyValue7_BT6), 9.1 billion positions, with the network BT6 | The first 102 million brought a Stockfish network **+4.5 ± 3.3** normalised Elo (95 %, 25,000 nodes a move) |

## Pick one of these three

*Round 1, 1 January 2027.* Each patch is one commit, in a pull request of its own, on [today's lc0 master](https://github.com/LeelaChessZero/lc0/commit/ee70687b9e3182b38944523d75a2e156df55b498).

| Patch | What it does | What speaks for it | Size | To know before |
| --- | --- | --- | --- | --- |
| **[#1 Read PGN games in which Black begins](https://github.com/official-rsi/rsi-chess-labeller/pull/1)** | Today `1... e5` ends the program with "Opening book move seems illegal", and the moves of such a game are turned around for the wrong side | Two of the three new tests fail on master | +92 −3 | The same reader takes the opening books of selfplay |
| **[#2 Read castling and promotions written as in UCI](https://github.com/official-rsi/rsi-chess-labeller/pull/2)** | Today `e1g1` in a PGN file moves the king and leaves the rook behind, without an error | Two new tests fail without it | +27 | Stands on #1. Chess programs write such files when they are told to, for example fastchess with `notation=uci` |
| **[#3 `lc0 relabel`](https://github.com/official-rsi/rsi-chess-labeller/pull/3)** | Writes the network's value of every position in a PGN file, with the real history of the game. That makes training labels out of the games of any engine | The same values as `go nodes 1` prints in **458 of 458 positions** | +193 | Stands on #1 and #2. It is a smaller form of the mode on `main`: no jobs, no choice of positions |

**One line in the pull request is enough:**

- **Take it:** say so, and the pull request to lc0 follows. Or take the commit yourself, it is made for master.
- **Reject it:** close it and say why.
- **None of the three:** say so in any of them, with a word on what you would rather see.

## More

- [Iteration 1](it1.md): how the labels were made, how we know that they are right, and how to make your own.
- [Contributing guidelines](CONTRIBUTING.md): the branches, and how a patch gets to lc0.
- `main` is lc0 master of 31 December 2026 with the mode that made the labels and [its tools](../relabel). It is there to be used and read, not to be merged.
