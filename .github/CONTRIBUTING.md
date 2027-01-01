# Contributing to the labeller of Stockfish RSI

**Goal:** get what helps into [lc0](https://github.com/LeelaChessZero/lc0), one patch at a time. The [front page](README.md) shows the patches that the loop proposes, [iteration 1](it1.md) holds the rest.

## Who does what

- **[Viren6](https://github.com/Viren6) develops the RSI loop** and brings each new state of the labeller to `main`.
- **Maintainers own the patches.** They decide how each one is cleaned up, tested and prepared for lc0.

## Branches

| Branch | Purpose |
| --- | --- |
| `main` | lc0 master with the mode that made the labels, and its tools |
| `lc0-master` | lc0 master, the base of the pull requests |
| `it1-NAME` | A patch of the front page. `it1-uci-moves` stands on `it1-pgn-reader`, `it1-relabel` on both |
| `it1-commits` | One commit for each change of iteration 1, on the code that made the labels |
| `it1-overview` | `main` as it was at the end of iteration 1 |

## Pick a proposal

- **Take it:** say so in its pull request, and a pull request to lc0 follows, rebased on the newest master. You can also take the commit yourself.
- **Reject it:** close the pull request and say why.
- **None of the three:** say so in any of them, with a word on what you would rather see.

Branches are changed by new commits only, never by a force push. lc0's own tests (`meson test -C build`) hold here, too.
