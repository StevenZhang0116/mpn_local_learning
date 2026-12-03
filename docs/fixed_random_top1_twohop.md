# Two-hop recall under `fixed_random_top1`: steps, chains and initial scale

`twohop_K8_d15` with `--mp-input-routing fixed_random_top1` at width 256 ended its
30000 steps with one-hop at 1.00 and two-hop at chance for BPTT, `local_direct` and
`local_diag_rflo` (run `dmpn_twohop_K8_d15_20261129_205059_28ce0a8ffdfc`), while
`twohop_K4_d15` was learned by BPTT and diagonal RFLO in the same number of steps at
width 128 and 256. This page records what was measured about that gap on 2026-11-30.

In short, for BPTT:

- K=8 is learnable, and 30000 steps is far too few. At width 256 two-hop accuracy
  leaves chance between step 44000 and 50000 and is 0.39 to 0.49 after 400000 steps.
- The number of steps roughly doubles with every added symbol.
- Width 256 is below the number of chains K=8 needs, and widening the network does not
  help beyond about 512 to 1024 unless the embedding's initial scale stops shrinking
  with the width.
- The slowness belongs to top-1 routing. Under `dense` routing BPTT learns K=8 at width
  128 within about 1000 steps (see "Other routings in the saved runs").

The measurements come from `scripts/analysis/top1_chains.py`, which trains the routed
network as the independent chains it is. Every chain run on this page is BPTT, so
nothing here is about the local rules. The script can also train `local_direct` and
`local_diag_rflo` (`--rules`), but no such run is recorded yet. There is one stream of
training batches per K. One section near the end reads saved `train_mpn.py` runs to
place the other routings.

## The network as independent chains

With `fixed_random_top1` and equal layer widths, every MP unit reads one unit of the
layer below and the assignment is a permutation. An embedding and `L` MP layers of
width `N` are then `N` separate scalar chains of `L` synapses. Only the dense embedding
in front and the linear readout behind mix them. Every run on this page has two MP
layers, where a chain is:

```text
x(t)  = tanh(e . u(t) + beta)                    the chain's embedding unit
a1(t) = tanh(w1 (1 + m1(t-1)) x(t)  + b1)        first MP layer, one synapse
a2(t) = tanh(w2 (1 + m2(t-1)) a1(t) + b2)        second MP layer, one synapse
m1(t) = clip(lam m1(t-1) + eta a1(t) x(t),  -1, 1)
m2(t) = clip(lam m2(t-1) + eta a2(t) a1(t), -1, 1)
logits = V a2(T)                                 at the last step
```

![A network of width 6 as built, and the same units reordered into six
chains](../scripts/analysis/illustrations/top1_chains.png)

The figure shows a network of width 6 twice: as built, and with its units reordered so
that every chain sits on one row. One chain is drawn in ink in both panels. The wiring
is read from a network `train_mpn.py` builds, by
`scripts/analysis/illustrations/plot_top1_chains.py`.

A chain sees the whole trial through one embedding unit and keeps two numbers of
memory. Nothing looks a stored pair up by its content: "A_a went with B_b" and "B_b went
with C_c" have to be combined inside single chains, and the readout adds the chains up.

`top1_chains.py check` compares this model with a network on one batch, in float64:
the final-step logits, the loss, and every gradient under `bptt`, `local_direct` and
`local_diag_rflo`. For the network `train_mpn.py` builds at K=8 and width 256, and for
the saved networks of the K=8 run above and of the K=4 run at width 128 (the ones each
of the three rules trained), nothing differs by more than 1.8e-14. The MP weights that
are not routed get exactly zero gradient under every rule. The same holds with other
numbers of MP layers: `check --layers 3` at K=8 and width 256 differs by 1.7e-16, and
`tests/test_top1_chains.py` repeats the comparison on small networks of one to four MP
layers with the modulation bound active.

The recursion itself lives in `core/mpn_chains.py`. `train_mpn.py --mp-chains` runs a
network through it as well, with the training script's own tasks, rules and input
modes (see
[training_and_outputs.md](training_and_outputs.md#one-memory-entry-per-unit-under-fixed_random_top1---mp-chains)).
The runs on this page were made by `top1_chains.py`, before that flag existed.

## The runs

Six runs, BPTT, seed 0, `twohop_K<K>_d15`, the setting of the saved `train_mpn.py` runs:
Adam at 1e-3, batch 128, gradient-norm clip 10, eta 0.3, lam 0.99, float32, the same
initial distributions. One run trains many blocks at once. A block is one network; the
blocks of a run share the training batches and the held-out set and differ in width and
in their initial parameters. Blocks of the same width are replicate initial parameters,
not replicate data.

| Tag | K | Chains per block | Steps | Minutes on one A100 |
|---|---|---|---|---|
| `K4` | 4 | 8 12 16 24 32 48 64 96 128 128 256 256 512 1024 | 60000 | 19 |
| `K5` | 5 | 16 32 48 64 96 128 192 256 256 512 1024 1024c256 | 100000 | 34 |
| `K6` | 6 | 32 64 96 128 192 256 256 384 512 1024 1024c256 | 160000 | 60 |
| `K7` | 7 | 64 128 192 256 256 384 512 768 1024 1024c256 | 250000 | 110 |
| `K8` | 8 | 128 256 256 256 384 512 512 768 1024 1024 1024c256 | 400000 | 231 |
| `K8wide` | 8 | 2048 4096 4096c256 | 400000 | 308 |

`1024c256` is a block of 1024 chains whose per-chain initial scales are those of a
width-256 network. `train_mpn.py` draws the embedding weights uniformly within
`sqrt(6 / (3K + N))` and the embedding bias and both MP biases with standard deviation
`1 / sqrt(N)`, so all three shrink as the width `N` grows. The MP weights do not: with
`--mp-weight-init-scale active_fanin` their bound is `sqrt(3)` at any width. A plain
`1024` uses the scales of width 1024.

Accuracy is measured on 4096 held-out histories, each asked as a one-hop and as a
two-hop query. In the tables below:

- "from step" is the first logged step from which the condition holds for three logged
  steps in a row. Steps were logged every 500 (K=4), 1000 (K=5, 6) or 2000 (K=7, 8).
- "clear of chance" means above `1/K` by five standard errors of the held-out set
  (above 0.151 at K=8).
- "at the end" is the mean of the last five logged steps.
- `(K-1)^3` is 27, 64, 125, 216 and 343 for K=4 to 8. It is the number of dimensions of
  the three-way part of a function of the queried triple (a, b, c), which the readout
  must cancel to represent the target exactly (see "Where the answer sits"). Widths are
  given against it because accuracy turns out to scale with it. It is not a bound.

Where both exist, the chain runs agree with the saved `train_mpn.py` runs. Their batches
and initial parameters are different draws, so the agreement is statistical. At K=4,
BPTT held two-hop above 0.9 from step 22600 (width 128) and 21000 (width 256) in the
saved runs, and from 18000 to 23000 here. At K=8 and width 256, two-hop is at chance at
step 30000 in both (0.13, 0.13 and 0.12 for the three blocks here).

## Results

### Width 256

This is what `--hidden 256 256` gives. Two or three blocks per K, separated by a slash.

| K | Steps run | Two-hop clear of chance from step | >= 0.5 from | >= 0.9 from | Two-hop at the end |
|---|---|---|---|---|---|
| 4 | 60000 | 6000 / 3000 | 14500 / 11500 | 23000 / 18000 | 1.000 / 1.000 |
| 5 | 100000 | 10000 / 11000 | 24000 / 32000 | 48000 / 56000 | 0.998 / 0.993 |
| 6 | 160000 | 15000 / 18000 | 70000 / 62000 | not reached | 0.858 / 0.869 |
| 7 | 250000 | 22000 / 32000 | 150000 / not reached | not reached | 0.674 / 0.487 |
| 8 | 400000 | 50000 / 44000 / 46000 | not reached | not reached | 0.390 / 0.487 / 0.406 |

One-hop accuracy is above 0.99 by step 6000 in every one of these blocks. At K=8 the
three blocks were still rising at the end, by about 0.04 per 100000 steps.

### Steps per added symbol

The blocks of 1024 chains with width-256 scales have enough chains for every K up to 8,
so they show the cost of K alone.

| K | Two-hop clear of chance from step | >= 0.5 from | >= 0.9 from | Two-hop at the end |
|---|---|---|---|---|
| 5 | 10000 | 21000 | 32000 | 1.000 |
| 6 | 13000 | 38000 | 64000 | 0.998 |
| 7 | 20000 | 68000 | 148000 | 0.977 |
| 8 | 30000 | 140000 | 338000 | 0.925 |

The step from which two-hop holds 0.9 grows by 2.0, 2.3 and 2.3 times per added symbol.
Along this series the chains fall from 16 to 3 times `(K-1)^3`, so a part of the growth
may be width: with 4096 chains at the same scales, K=8 holds 0.9 from step 196000. Why
the factor is about two has not been examined.

### Every block

`top1_chains.py summary K4 K5 K6 K7 K8 K8wide` prints these numbers from the stored
metrics.

K=4, 60000 steps, `(K-1)^3` = 27:

| Chains | Chains / (K-1)^3 | One-hop >= 0.99 from | Two-hop clear of chance from | >= 0.5 from | >= 0.9 from | Two-hop at the end |
|---|---|---|---|---|---|---|
| 8 | 0.30 | 41500 | — | — | — | 0.256 |
| 12 | 0.44 | 6500 | — | — | — | 0.267 |
| 16 | 0.59 | 5000 | 34500 | — | — | 0.465 |
| 24 | 0.89 | 4000 | 9000 | 26500 | — | 0.576 |
| 32 | 1.19 | 3000 | 6000 | 10500 | 56500 | 0.902 |
| 48 | 1.78 | 3000 | 6500 | 17000 | 36500 | 0.992 |
| 64 | 2.37 | 1500 | 6000 | 12500 | 32000 | 0.999 |
| 96 | 3.56 | 1500 | 8500 | 14500 | 26000 | 1.000 |
| 128 | 4.74 | 1000 | 6000 | 10500 | 18000 | 1.000 |
| 128 | 4.74 | 1000 | 6000 | 13500 | 19000 | 1.000 |
| 256 | 9.48 | 1000 | 6000 | 14500 | 23000 | 1.000 |
| 256 | 9.48 | 1000 | 3000 | 11500 | 18000 | 1.000 |
| 512 | 18.96 | 1000 | 6500 | 16500 | 25500 | 1.000 |
| 1024 | 37.93 | 1000 | 7500 | 15500 | 21500 | 1.000 |

K=5, 100000 steps, `(K-1)^3` = 64:

| Chains | Chains / (K-1)^3 | One-hop >= 0.99 from | Two-hop clear of chance from | >= 0.5 from | >= 0.9 from | Two-hop at the end |
|---|---|---|---|---|---|---|
| 16 | 0.25 | 19000 | — | — | — | 0.222 |
| 32 | 0.50 | 6000 | 47000 | — | — | 0.394 |
| 48 | 0.75 | 3000 | 15000 | 51000 | — | 0.586 |
| 64 | 1.00 | 3000 | 21000 | 61000 | — | 0.659 |
| 96 | 1.50 | 2000 | 12000 | 29000 | 73000 | 0.951 |
| 128 | 2.00 | 2000 | 10000 | 27000 | 64000 | 0.985 |
| 192 | 3.00 | 2000 | 11000 | 28000 | 69000 | 0.970 |
| 256 | 4.00 | 2000 | 10000 | 24000 | 48000 | 0.998 |
| 256 | 4.00 | 2000 | 11000 | 32000 | 56000 | 0.993 |
| 512 | 8.00 | 1000 | 13000 | 30000 | 43000 | 1.000 |
| 1024 | 16.00 | 1000 | 11000 | 30000 | 44000 | 1.000 |
| 1024, width-256 scales | 16.00 | 1000 | 10000 | 21000 | 32000 | 1.000 |

K=6, 160000 steps, `(K-1)^3` = 125:

| Chains | Chains / (K-1)^3 | One-hop >= 0.99 from | Two-hop clear of chance from | >= 0.5 from | >= 0.9 from | Two-hop at the end |
|---|---|---|---|---|---|---|
| 32 | 0.26 | 10000 | 143000 | — | — | 0.206 |
| 64 | 0.51 | 6000 | 26000 | — | — | 0.408 |
| 96 | 0.77 | 4000 | 25000 | — | — | 0.504 |
| 128 | 1.02 | 4000 | 20000 | 74000 | — | 0.679 |
| 192 | 1.54 | 3000 | 22000 | 79000 | — | 0.769 |
| 256 | 2.05 | 2000 | 15000 | 70000 | — | 0.858 |
| 256 | 2.05 | 2000 | 18000 | 62000 | — | 0.869 |
| 384 | 3.07 | 2000 | 20000 | 58000 | 130000 | 0.946 |
| 512 | 4.10 | 2000 | 20000 | 57000 | 115000 | 0.963 |
| 1024 | 8.19 | 2000 | 27000 | 55000 | 87000 | 0.991 |
| 1024, width-256 scales | 8.19 | 1000 | 13000 | 38000 | 64000 | 0.998 |

K=7, 250000 steps, `(K-1)^3` = 216:

| Chains | Chains / (K-1)^3 | One-hop >= 0.99 from | Two-hop clear of chance from | >= 0.5 from | >= 0.9 from | Two-hop at the end |
|---|---|---|---|---|---|---|
| 64 | 0.30 | 10000 | 58000 | — | — | 0.296 |
| 128 | 0.59 | 6000 | 50000 | — | — | 0.381 |
| 192 | 0.89 | 4000 | 24000 | 196000 | — | 0.548 |
| 256 | 1.19 | 4000 | 22000 | 150000 | — | 0.674 |
| 256 | 1.19 | 4000 | 32000 | — | — | 0.487 |
| 384 | 1.78 | 2000 | 26000 | 130000 | — | 0.760 |
| 512 | 2.37 | 2000 | 32000 | 138000 | — | 0.759 |
| 768 | 3.56 | 2000 | 38000 | 118000 | — | 0.856 |
| 1024 | 4.74 | 2000 | 46000 | 120000 | — | 0.886 |
| 1024, width-256 scales | 4.74 | 2000 | 20000 | 68000 | 148000 | 0.977 |

K=8, 400000 steps, `(K-1)^3` = 343:

| Chains | Chains / (K-1)^3 | One-hop >= 0.99 from | Two-hop clear of chance from | >= 0.5 from | >= 0.9 from | Two-hop at the end |
|---|---|---|---|---|---|---|
| 128 | 0.37 | 6000 | 70000 | — | — | 0.308 |
| 256 | 0.75 | 4000 | 50000 | — | — | 0.390 |
| 256 | 0.75 | 4000 | 44000 | — | — | 0.487 |
| 256 | 0.75 | 6000 | 46000 | — | — | 0.406 |
| 384 | 1.12 | 4000 | 44000 | — | — | 0.494 |
| 512 | 1.49 | 4000 | 50000 | 266000 | — | 0.663 |
| 512 | 1.49 | 4000 | 42000 | 234000 | — | 0.686 |
| 768 | 2.24 | 4000 | 72000 | 304000 | — | 0.628 |
| 1024 | 2.99 | 2000 | 72000 | 294000 | — | 0.662 |
| 1024 | 2.99 | 2000 | 72000 | 334000 | — | 0.575 |
| 2048 | 5.97 | 4000 | 96000 | — | — | 0.397 |
| 4096 | 11.94 | 6000 | 118000 | — | — | 0.241 |
| 1024, width-256 scales | 2.99 | 2000 | 30000 | 140000 | 338000 | 0.925 |
| 4096, width-256 scales | 11.94 | 2000 | 36000 | 90000 | 196000 | 0.979 |

### Chains needed

Accuracy at the end follows the number of chains relative to `(K-1)^3`, with no sharp
threshold.

- Below the count, accuracy is partial and rises slowly. Blocks near 0.75 of the count
  ended at 0.47 and 0.58 (K=4, 16 and 24 chains), 0.59 (K=5, 48 chains), 0.50 (K=6, 96
  chains) and 0.39 to 0.49 (K=8, 256 chains), all still rising.
- Where the runs were long enough to level off, accuracy near 1 took 1.5 to 2 times the
  count: 0.90 with 32 chains and 0.99 with 48 at K=4, 0.95 with 96 at K=5.
- At K=6 and above the wider blocks were still improving when the runs ended, so their
  final accuracies are lower bounds.
- One-hop is learned with very few chains: 8 chains reach 0.99 at K=4.

### Width and initial scale

Among the blocks that use the scales of their own width, wider is better up to 1024 at
K=6 and K=7. At K=8 it is not: 512 chains end at 0.66 to 0.69, 1024 at 0.58 to 0.66,
2048 at 0.40 and 4096 at 0.24. The widest blocks also leave chance last (step 96000 and
118000).

With the per-chain scales held at those of width 256, more chains are faster at every K
tested:

| K | 1024 chains, own scales: >= 0.9 from step | 1024 chains, width-256 scales |
|---|---|---|
| 5 | 44000 | 32000 |
| 6 | 87000 | 64000 |
| 7 | not reached (0.886 at 250000) | 148000 |
| 8 | not reached (0.58 to 0.66 at 400000) | 338000 |

So under this routing the slowdown of wide networks comes from the initial scales, not
from the number of chains. Each chain reads one embedding unit, and nothing sums over
the width to offset an embedding that starts smaller. Which of the three rescaled
quantities matters (embedding weights, embedding bias, MP biases) was not separated.

### Where the answer sits

`top1_chains.py tuning` and `readout` look inside the stored snapshots. On two-hop
trials, a chain's final activity is averaged for every queried triple (a, b = f(a),
c = g(b)), and the resulting K x K x K table is split into main effects, two-way parts
and a three-way part. Each variance is the product of two estimates from random halves
of the trials, so trial-to-trial noise does not count.

The main effect of c is the "answer part": how much the chain's mean activity differs
between answers. It is the only part a linear readout can use for the two-hop answer,
and it is zero for a chain that does not link a to b to c. The three-way part is not a
marker of that link. A response to the query multiplied by a memory of the stored
(b, c) pairs has a three-way part and no answer part.

The answer part appears late and grows with accuracy. Summed over the chains of a block
(80000 two-hop trials):

| Step | K=8, 256 chains: two-hop | chains with an answer part | summed answer part | K=8, 1024 chains at width-256 scales: two-hop | chains | summed |
|---|---|---|---|---|---|---|
| 20000 | 0.126 | 0 | 0.0000 | 0.134 | 1 | 0.0002 |
| 40000 | 0.142 | 0 | 0.0005 | 0.175 | 5 | 0.0017 |
| 60000 | 0.186 | 8 | 0.0022 | 0.249 | 15 | 0.0040 |
| 100000 | 0.269 | 25 | 0.0062 | 0.390 | 53 | 0.0135 |
| 180000 | 0.361 | 50 | 0.0136 | 0.611 | 111 | 0.0371 |
| 280000 | 0.420 | 55 | 0.0172 | 0.853 | 187 | 0.0665 |
| 400000 | 0.477 | 58 | 0.0207 | 0.932 | 203 | 0.0862 |

A chain is counted when its answer part is above 1e-4. K=4 with 128 chains goes through
the same sequence between step 5000 and 20000 (1, 5, 16 and 39 chains at steps 5000,
10000, 15000 and 20000, two-hop 0.30 to 0.93). At step 20000 the K=8 network of width
256 answers one-hop queries at 0.99 and has no answer signal for two-hop queries in any
chain.

Over the same steps the embedding weights of the A symbols shrink and then grow back.
At width 256 and K=8 their mean magnitude is 0.074 at step 0, 0.045 at step 10000,
0.051 at step 30000 and 0.26 at step 400000. One-hop queries never show an A symbol at
the query step. Whether this early shrinking causes the delay was not tested.

The answer part is a small share of what the chains carry, and the readout is a
cancellation over nearly all of them. For three snapshots at the end of training:

| | K=8, 1024 chains at width-256 scales | K=8, 256 chains | K=4, 128 chains |
|---|---|---|---|
| Two-hop / one-hop, all chains | 0.932 / 0.998 | 0.477 / 0.996 | 1.000 / 1.000 |
| Share of the variance across triples: query (A) | 81.7 % | 62.9 % | 71.3 % |
| Share: answer part (C) | 0.3 % | 0.4 % | 1.9 % |
| Share: three-way part | 2.9 % | 6.9 % | 6.3 % |
| 8 random chains out of the readout | 0.821 / 0.995 | 0.300 / 0.940 | 0.880 / 0.989 |
| 16 random chains out | 0.696 / 0.992 | 0.259 / 0.867 | 0.815 / 0.969 |
| 64 random chains out | 0.426 / 0.947 | 0.172 / 0.509 | 0.474 / 0.666 |

Taking 8 of 1024 chains out at random moves the K=8 network's two-hop accuracy from 0.93
to 0.82 and leaves one-hop at 0.995. No small group of chains holds the answer either:
with only the 512 chains of largest answer part in the readout, two-hop is 0.39.

Chains that start with a small first-layer weight contribute little. Sorted by `|w1|`
at step 0, the quarter with the smallest values holds 2 %, 8 % and 6 % of the summed
answer part in the three snapshots above, and the quarter with the largest holds 51 %,
40 % and 34 %. The initial `|w2|` and the initial embedding weights predict much less.
This is a correlation across chains; no run changed the initial `w1`.

## Other routings in the saved runs

For scale, the same task under the other routings: the saved `train_mpn.py` runs of
`twohop_K8_d15` at `--hidden 128 128` and 15000 steps, one run per routing, seed 0,
otherwise the settings of the run at the top of this page. BPTT only, mean of the last
ten recorded steps (14100 to 14999) on the run's held-out set of 192 trials per query
kind:

| `--mp-input-routing` | Run | One-hop | Two-hop |
|---|---|---|---|
| `dense` | `dmpn_twohop_K8_d15_20261125_172129_eb0aa7ba9f01` | 1.000 | 1.000 |
| `top1_abs` | `dmpn_twohop_K8_d15_20261125_021812_9a4aa847dda2` | 0.223 | 0.132 |
| `row_top1_abs` | `dmpn_twohop_K8_d15_20261125_035155_e4ca68377d3f` | 0.523 | 0.135 |
| `fixed_random_top1` | `dmpn_twohop_K8_d15_20261125_114642_df7fd86fb286` | 1.000 | 0.127 |

Under dense routing BPTT holds two-hop above 0.9 from step 1000. In the same 15000
steps no top-1 routing moves two-hop off chance (0.125), and the two whose winner
depends on the input have not learned one-hop either. For `fixed_random_top1` the chain
runs above show that this is a matter of steps and chains. `top1_abs` and `row_top1_abs`
were not trained longer, and the chain model does not describe them, because their
routing changes with the input.

The four runs differ in `--input-mode` (`match` for `top1_abs` and `row_top1_abs`,
`exact` for the other two). It does not enter BPTT: the `dense` and `fixed_random_top1`
runs made with `match` (`ad9b6ab4c171`, `78067e691d6f`) have the same BPTT curve, record
for record.

## What this does not establish

- Where K=8 at width 256 levels off. It was still rising at step 400000.
- Whether `top1_abs` and `row_top1_abs` learn two-hop with more steps or units.
- Anything about `local_direct` and `local_diag_rflo` beyond K=4. In the saved K=4 runs
  diagonal RFLO follows BPTT (two-hop 0.99 over the last 1000 of 30000 steps) and
  `local_direct` stalls (0.56 at width 256, 0.66 at width 128).
- Other seeds. Every K has one stream of batches.
- The cause of the doubling per symbol, and of the early shrinking of the A embedding.

## Consequences for training runs

- Do not read a two-hop failure under this routing from 30000 steps at K >= 6.
- K=8 stays out of reach for `train_mpn.py`, and no longer for lack of time. The
  30000-step, three-rule run at width 256 took 9.6 hours (1.15 s per step, with the
  held-out set scored after every step, as the loop then did). With `--mp-chains` and
  the held-out set scored every 100 steps, a step was measured at 0.09 s, and at 0.09 s
  and 0.16 s at widths 1024 and 4096. What is missing is in the task: BPTT needs more than ten times the
  steps, at least 1024 units, and an embedding scale that does not shrink with the
  width, for which `train_mpn.py` has no option.
- K=5 at width 256 is the next harder setting that fits: BPTT holds two-hop above 0.9
  from step 48000 to 56000. The command of the saved runs with the task changed and
  `--mp-chains` added. A step of it was measured at 0.07 s on an A100, which makes
  80000 steps under 2 hours; without the flag a step takes 0.55 s, about 12 hours:

```bash
python scripts/training/train_mpn.py --task twohop_K5_d15 --hidden 256 256 --no-residual \
  --eta 0.3 --lam 0.99 \
  --mp-input-routing fixed_random_top1 --mp-weight-init-scale active_fanin \
  --local-bias-mode exact --cross-layer-steps 0 --input-mode exact \
  --rules bptt local_direct local_diag_rflo \
  --optimizer adam --lr 0.001 --lr-schedule constant \
  --steps 80000 --runs 1 --seed 0 --mp-chains
```

## Files and commands

The runs are in `scripts/analysis/top1_chains/`, which git ignores (about 75 MB): per
tag the setting (`<tag>.json`), the log, the metrics of every logged step, 8 to 20
snapshots of the parameters and the state `--resume` continues from, and next to them
the logs of the `tuning` and `readout` commands below. The runs were made with an
earlier copy of the script and re-written into this layout with the tensors unchanged,
so the training logs have that copy's header lines and its tags (`K8n` for `K8`, `K8w`
for `K8wide`). Re-running the first 1500 steps of `K4` with the present script gave the
stored metrics to every printed digit.

```bash
python scripts/analysis/top1_chains.py check
python scripts/analysis/top1_chains.py check --checkpoint checkpoints/dmpn_twohop_K8_d15_20261129_205059_28ce0a8ffdfc/seed0/bptt.pt

python scripts/analysis/top1_chains.py train --symbols 4 --tag K4 --steps 60000 --log-every 500 --snap-every 5000 \
  --widths 8 12 16 24 32 48 64 96 128 128 256 256 512 1024
python scripts/analysis/top1_chains.py train --symbols 5 --tag K5 --steps 100000 --log-every 1000 --snap-every 10000 \
  --widths 16 32 48 64 96 128 192 256 256 512 1024 1024c256
python scripts/analysis/top1_chains.py train --symbols 6 --tag K6 --steps 160000 --log-every 1000 --snap-every 20000 \
  --widths 32 64 96 128 192 256 256 384 512 1024 1024c256
python scripts/analysis/top1_chains.py train --symbols 7 --tag K7 --steps 250000 --log-every 2000 --snap-every 25000 \
  --widths 64 128 192 256 256 384 512 768 1024 1024c256
python scripts/analysis/top1_chains.py train --symbols 8 --tag K8 --steps 400000 --log-every 2000 --snap-every 20000 \
  --widths 128 256 256 256 384 512 512 768 1024 1024 1024c256
python scripts/analysis/top1_chains.py train --symbols 8 --tag K8wide --steps 400000 --log-every 2000 --snap-every 20000 \
  --widths 2048 4096 4096c256

python scripts/analysis/top1_chains.py summary K4 K5 K6 K7 K8 K8wide
python scripts/analysis/top1_chains.py tuning K8 --blocks 2 10 --steps 20000 40000 60000 100000 180000 280000 400000
python scripts/analysis/top1_chains.py tuning K4 --blocks 9 --steps 5000 10000 15000 20000 30000 60000
python scripts/analysis/top1_chains.py readout K8 --block 10 --step 400000
python scripts/analysis/top1_chains.py readout K8 --block 2 --step 400000
python scripts/analysis/top1_chains.py readout K4 --block 9 --step 60000
```

The `train` lines are the commands of the stored runs. `train` does not overwrite a tag
that has files, so repeating one as it stands is refused: give it another `--tag` or
`--output-dir`. A stored run continues from its last step when its `train` command is
repeated with `--resume` and a larger `--steps`. Usage of the script:
[analysis_scripts.md](analysis_scripts.md#fixed_random_top1-as-independent-chains).
