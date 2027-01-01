# New scores for training data

From a binpack file of the trainer to the same file with the scores of a Leela network, here with BT6:

```
g++ -O2 -std=c++20 -I NNUE_PYTORCH/data_loader/cpp relabel/bptool.cpp -o bptool

./bptool games IN.binpack IN.games

lc0 relabel --weights=bt6.pb.gz --backend=lc0ex-cuda \
  --backend-opts=lc0ex=bt6_fp16_sm120_cuda13.1.lc0ex,graph=linear,value_head=winner,policy_grill=0.4315,policy_optimistic_st=0.5685,gpu=0 \
  --games=IN.games --labels=IN.lab --batch=64 --threads=2 --quiet-only=true

./bptool pack IN.games IN.lab relabel/bt6_score.tab OUT.binpack
```

- `NNUE_PYTORCH` is a copy of [nnue-pytorch](https://github.com/official-stockfish/nnue-pytorch).
- The backend `lc0ex-cuda` and its compiled programs come from [Kovax007's branch](https://github.com/Kovax007/lc0/tree/lc0ex-bt6-native), on which the branch `it1-commits` stands. Other networks run with lc0's usual backends.
- 64 is the largest batch of this FP16 program.
- `value_head=winner` and FP16 are what the public BT6 labels were made with. INT8 is too noisy.

## Options of `lc0 relabel`

| Option | Meaning |
| --- | --- |
| `--games`, `--labels` | One file of games, and the file for its values |
| `--jobs=FOLDER` | All `*.games` files of a folder instead. Several programs, one for each GPU, can share the folder. They end at a file `stop`, or at a file `end` when no work is left |
| `--quiet-only=true` | Leaves out positions in check and those whose move captures or promotes, which the trainer never reads |
| `--every=N`, `--seed=S` | One position of N, drawn by a hash |
| `--far=1000`, `--far-every=M` | Of the positions whose own score is at least so far from 0 only one of N × M |
| `--marked=true` | Only positions with the score 32001, the others are their history |

## Files

- **Games:** Monty's value format. 43 bytes with the start position and the result, then for every move 16 bits for the move and 16 for the score, then four zero bytes.
- **Values:** records of 16 bytes: number of the game (u32), ply in the game (u16), 0 (u16), Q (f32) and D (f32) for the side to move.

| Tool | Purpose |
| --- | --- |
| `bptool.cpp` | `games`, `single`: a binpack file as whole games or as single positions. `pack`: games and values as a binpack file. Positions without a value get the score 32002, or are left out with `SPARSE=1` |
| `bt6_score.tab` | The score for every Q, 65,537 numbers, read from the public BT6 labels. lc0's formula for centipawns, 660.6 · Q / (1 − 0.9751875 · Q¹⁰), gives the same within one point up to Q = 0.99 |
| `btcmp.py GAMES VALUES` | How far the scores in a file of games lie from the values of the network |
