# `contextdelaydm1`: where the angle accuracy is lost

Five `contextdelaydm1` runs of 2026-12-01 and 2026-12-02 end near the same validation
angle accuracy under BPTT, about 0.8, whatever the setting tried (`--eta`, `--lam`, the
modulation bound, the activation). This page records what the networks those runs saved
do on the trials they lose. It was measured on 2026-12-03 with
`scripts/analysis/contextdelaydm_errors.py`, which trains nothing.

In short, for the six networks BPTT trained:

- The comparison of the two stimuli is right. The output is nearer the target than the
  other stimulus in 99.1% to 99.8% of trials, and it rounds to the other stimulus's
  direction in 0.1% or less.
- The angle accuracy is lost on outputs that lie between the two stimulus directions:
  they favour the target and are more than 22.5° from it. That is 14% to 20% of trials.
- 74% to 83% of the wrong steps are at the smallest of the three strength differences
  (0.16). There the angle accuracy is 0.53 to 0.63 while the output is nearer the
  target in 97.5% to 99.3% of trials.
- At a fixed difference the output follows the mean strength of the two stimuli, which
  the task says to ignore. Both stimulus directions get more weight as the mean
  strength grows. At the smallest difference and the highest fifth of mean strengths
  the other stimulus's direction has a weight of 0.58 to 0.72 against 0.91 to 1.05 for
  the target's, and the angle accuracy is 0.19 to 0.26.
- The unattended modality moves the output little, and against the target: the output
  leans slightly less toward the target when the target is also the stronger stimulus
  in the unattended modality.

Diagonal RFLO's networks make the same kind of error in the tanh runs with the hard
bound. `local_direct`'s networks also get the comparison wrong in the tanh runs (the
output is nearer the other stimulus in 2.4% to 15% of trials), follow the unattended
modality and the target's duration more, and let the response fade.

The validation accuracy of a training log is counted on 384 trials drawn once per seed.
On that set a saved network scores between 0.044 below and 0.012 above what it scores
on 20000 new trials, and the draw of 384 trials alone moves a BPTT network's angle
accuracy by 0.017 to 0.020 (standard deviation).

## The task and its score

A trial shows two stimuli one after the other. Each has a direction, one of 8, and a
strength in each of two modalities. The two directions are 90°, 135° or 180° apart. In
each modality the two strengths are `mean + c` and `mean - c`, with the mean uniform in
0.8 to 1.2 and `c` one of 0.08, 0.16 and 0.32, so they differ by 0.16, 0.32 or 0.64.
The two modalities are drawn independently of each other. The target is the direction
of the stimulus that is stronger in modality 1, held as `(sin, cos)` on two outputs
from the moment fixation goes off. A third output follows fixation.

In these runs the inputs have no noise (`sigma_x = 0`), so a network's output is a
fixed function of the trial. Stimulus 1, the delay and stimulus 2 each last 5 to 39
steps of 40 ms, drawn per trial. The response lasts to the end of the batch, 13 to 119
steps.

The angle accuracy of the training log (`compute_acc`) is counted per step, over the
response without its first 100 ms and without the first quarter of what remains. A step
is correct when the direction of the two outputs, rounded to the nearest of the 8
directions, is the target's: when it is within 22.5° of the target. Outputs smaller
than 0.05 count as 0 first.

Two consequences for an output that is a weighted sum of the two stimulus directions:

- With the stimuli 90° or 135° apart it rounds to the target while the other
  direction's weight is below 0.41 of the target's (tan 22.5°). At 0.5 of the target's
  weight the output favours the target and is scored as wrong.
- With the stimuli opposite, the two weights cancel instead of turning the output. It
  stays on the line through the two directions and rounds to the target when the
  target's weight is the larger.

## The runs

All runs have a 256-unit embedding and two MP layers of 256, `--mp-input-routing
fixed_random_top1` with `--mp-chains`, `--input-mode diag_mtrace`, batch 128, Adam at
learning rate 0.001, and 100000 steps for each of `bptt`, `local_direct` and
`local_diag_rflo`. A run saves the network it has at the end of training.

| Label | Run | Setting |
|---|---|---|
| baseline | `dmpn_contextdelaydm1_20261201_224454_ebc133b7fe23` | tanh, `--eta 0.3 --lam 0.99`, hard bound; seed 0 |
| η 0.03 | `dmpn_contextdelaydm1_20261202_180111_cbef9d114a5a` | baseline with `--eta 0.03`; seeds 0 and 1 |
| η 0.03, λ 0.999 | `dmpn_contextdelaydm1_20261202_231903_d4ee1e2b3e31` | baseline with `--eta 0.03 --lam 0.999`; seed 0 (seed 1 was stopped after step 92800 and saved no network) |
| soft bound | `dmpn_contextdelaydm1_20261202_232351_92a4358c276e` | baseline with `--modulation-mode scaled_tanh`; seed 0 |
| ReLU | `dmpn_contextdelaydm1_20261202_232118_25f8170e3e79` | baseline with `--activation relu`; seed 0 |

A run with four MP layers (`dmpn_contextdelaydm1_20261201_224932_e35a101a1d04`) was
stopped at step 87200 and saved no network, so it is not on this page.

A run's networks are in `checkpoints/<run>/` and its training log is `log/<run>.log`.
The training figures and the `.npz` behind them, of the baseline, η 0.03, soft-bound
and ReLU runs, were moved from `figure/` to `temp_figure/` by `utils/move_figures.py`.
The η 0.03, λ 0.999 run and the four-layer run were stopped before they wrote theirs.

Every network was run on the same 20000 new trials (trial seed 0), drawn like the
training and validation batches, which gives 969616 scored steps. The angle accuracy
the script recomputes differs from `compute_acc`'s by one scored step for two of the 18
networks and by less than 1e-7 for the others.

## What is measured

Each trial is reduced to the mean of its two direction outputs over the scored steps.
Three descriptions of that mean output are used:

- **Angle from the target**, in degrees. Below 22.5° the output rounds to the target.
- **Lean toward the target**: where the output falls on the line from the other
  stimulus's direction (0) to the target's (1). Above 0.5 the output is nearer the
  target than the other stimulus.
- **Weights**: the output written as `w_target * target direction + w_other * other
  direction`, for the three quarters of trials whose stimuli are not opposite. The lean
  is `0.5 + (w_target - w_other) / 2`.

A trial then falls in one of three groups: its output rounds to the target, it is nearer
the target without rounding to it, or it is nearer the other stimulus. Only the last is
a wrong comparison.

## Results

### The comparison is right, the direction is not

| Setting | Rule | Angle accuracy | Rounds to the target | Nearer the target, does not round to it | Nearer the other stimulus |
|---|---|---|---|---|---|
| baseline | BPTT | 0.850 | 0.856 | 0.140 | 0.004 |
| | diagonal RFLO | 0.824 | 0.835 | 0.161 | 0.005 |
| | direct | 0.666 | 0.676 | 0.257 | 0.067 |
| η 0.03, seed 0 | BPTT | 0.837 | 0.842 | 0.150 | 0.007 |
| | diagonal RFLO | 0.833 | 0.835 | 0.163 | 0.003 |
| | direct | 0.779 | 0.780 | 0.190 | 0.030 |
| η 0.03, seed 1 | BPTT | 0.832 | 0.835 | 0.160 | 0.005 |
| | diagonal RFLO | 0.816 | 0.817 | 0.171 | 0.012 |
| | direct | 0.792 | 0.794 | 0.182 | 0.024 |
| η 0.03, λ 0.999 | BPTT | 0.829 | 0.835 | 0.158 | 0.007 |
| | diagonal RFLO | 0.823 | 0.825 | 0.171 | 0.004 |
| | direct | 0.766 | 0.771 | 0.204 | 0.025 |
| soft bound | BPTT | 0.809 | 0.811 | 0.181 | 0.009 |
| | diagonal RFLO | 0.764 | 0.770 | 0.203 | 0.027 |
| | direct | 0.571 | 0.577 | 0.275 | 0.148 |
| ReLU | BPTT | 0.791 | 0.796 | 0.202 | 0.002 |
| | diagonal RFLO | 0.689 | 0.688 | 0.253 | 0.059 |
| | direct | 0.804 | 0.819 | 0.172 | 0.009 |

The angle accuracy is per scored step and the other three columns are shares of trials.
The first two columns differ by 0.015 at most, so the mean output of a trial stands for
its steps.

For BPTT, 95% to 99% of the trials that do not round to the target are nearer the
target than the other stimulus. BPTT's six networks differ in the middle column (0.14
to 0.20) and hardly in the last (0.002 to 0.009).

### Almost all of it is at the smallest difference

Angle accuracy, and the share of trials nearer the target, by the strength difference in
the attended modality:

| Setting | Rule | Accuracy at 0.16 | at 0.32 | at 0.64 | Nearer at 0.16 | at 0.32 | at 0.64 | Share of the wrong steps at 0.16 |
|---|---|---|---|---|---|---|---|---|
| baseline | BPTT | 0.628 | 0.926 | 0.995 | 0.988 | 1.000 | 1.000 | 0.827 |
| | diagonal RFLO | 0.585 | 0.895 | 0.991 | 0.985 | 1.000 | 1.000 | 0.784 |
| | direct | 0.399 | 0.680 | 0.920 | 0.832 | 0.967 | 1.000 | 0.601 |
| η 0.03, seed 0 | BPTT | 0.628 | 0.892 | 0.991 | 0.980 | 0.998 | 1.000 | 0.761 |
| | diagonal RFLO | 0.598 | 0.908 | 0.993 | 0.993 | 1.000 | 1.000 | 0.803 |
| | direct | 0.531 | 0.842 | 0.964 | 0.920 | 0.990 | 1.000 | 0.708 |
| η 0.03, seed 1 | BPTT | 0.617 | 0.892 | 0.986 | 0.986 | 0.999 | 1.000 | 0.759 |
| | diagonal RFLO | 0.580 | 0.880 | 0.987 | 0.966 | 0.998 | 1.000 | 0.761 |
| | direct | 0.558 | 0.852 | 0.965 | 0.935 | 0.995 | 1.000 | 0.708 |
| η 0.03, λ 0.999 | BPTT | 0.596 | 0.900 | 0.992 | 0.979 | 0.999 | 1.000 | 0.790 |
| | diagonal RFLO | 0.575 | 0.902 | 0.993 | 0.989 | 0.999 | 1.000 | 0.802 |
| | direct | 0.499 | 0.833 | 0.966 | 0.931 | 0.993 | 1.000 | 0.714 |
| soft bound | BPTT | 0.555 | 0.879 | 0.993 | 0.975 | 0.999 | 1.000 | 0.777 |
| | diagonal RFLO | 0.501 | 0.807 | 0.984 | 0.925 | 0.994 | 1.000 | 0.705 |
| | direct | 0.375 | 0.551 | 0.785 | 0.709 | 0.865 | 0.983 | 0.485 |
| ReLU | BPTT | 0.534 | 0.840 | 0.999 | 0.993 | 1.000 | 1.000 | 0.745 |
| | diagonal RFLO | 0.450 | 0.732 | 0.885 | 0.848 | 0.975 | 1.000 | 0.590 |
| | direct | 0.567 | 0.851 | 0.992 | 0.974 | 1.000 | 1.000 | 0.735 |

Each difference holds a third of the trials. The last column is the share of all the
wrong scored steps that belong to trials with a difference of 0.16.

For the baseline's BPTT network the median angle of the output from the target is 16.2°
at a difference of 0.16, 6.7° at 0.32 and 3.8° at 0.64, and its 95th percentile is
48.4°, 24.5° and 12.8°. At the smallest difference the median is 6° inside the 22.5°
that rounding allows, and the mean output of 36% of the trials is outside it.

### The output follows the mean strength

The baseline's BPTT network, by fifths of the mean strength in the attended modality at
each difference. The two weights are over the trials whose stimuli are not opposite.

| Difference | Mean strength | Angle accuracy | Nearer the target | Weight on the target | Weight on the other |
|---|---|---|---|---|---|
| 0.16 | 0.80 to 0.88 | 0.690 | 0.973 | 0.435 | 0.104 |
| | 0.88 to 0.96 | 0.827 | 0.998 | 0.616 | 0.119 |
| | 0.96 to 1.04 | 0.826 | 1.000 | 0.751 | 0.196 |
| | 1.04 to 1.12 | 0.565 | 0.991 | 0.855 | 0.372 |
| | 1.12 to 1.20 | 0.236 | 0.976 | 0.908 | 0.585 |
| 0.32 | 0.80 to 0.88 | 0.934 | 0.999 | 0.683 | 0.051 |
| | 0.88 to 0.96 | 0.988 | 1.000 | 0.857 | -0.009 |
| | 0.96 to 1.04 | 0.989 | 1.000 | 0.969 | 0.001 |
| | 1.04 to 1.12 | 0.981 | 1.000 | 0.999 | 0.120 |
| | 1.12 to 1.20 | 0.746 | 0.999 | 0.985 | 0.344 |
| 0.64 | 0.80 to 0.88 | 0.996 | 1.000 | 1.031 | -0.023 |
| | 0.88 to 0.96 | 0.998 | 1.000 | 1.103 | -0.061 |
| | 0.96 to 1.04 | 0.997 | 1.000 | 1.123 | -0.086 |
| | 1.04 to 1.12 | 0.993 | 1.000 | 1.105 | -0.100 |
| | 1.12 to 1.20 | 0.993 | 1.000 | 1.103 | -0.036 |

An output that depended on the difference alone would have the same two weights in
every row of a difference. Here, at a difference of 0.16, the weight on the target's
direction goes from 0.43 to 0.91 and the weight on the other stimulus's direction from
0.10 to 0.58 as the mean strength rises from its lowest to its highest fifth. In the
highest fifth the other's weight is 0.64 of the target's, above the 0.41 that rounding
allows, and the angle accuracy is 0.24 with the output nearer the target in 97.6% of
trials. In the lowest fifth both weights are small and the output is short: 0.43 on the
target's direction, where the target asks for 1, and the angle accuracy is 0.69.

The same holds for every network. At a difference of 0.16:

| | Lowest fifth of mean strength: weight on target / other | Highest fifth: weight on target / other | Highest fifth: angle accuracy |
|---|---|---|---|
| BPTT, six networks | 0.376 to 0.453 / -0.061 to 0.104 | 0.908 to 1.051 / 0.585 to 0.716 | 0.186 to 0.259 |
| diagonal RFLO, six networks | 0.071 to 0.460 / -0.031 to 0.092 | 0.888 to 1.014 / 0.590 to 0.812 | 0.121 to 0.252 |
| direct, six networks | 0.263 to 0.507 / -0.055 to 0.211 | 0.717 to 1.020 / 0.530 to 0.706 | 0.241 to 0.285 |

Of BPTT's wrong steps at a difference of 0.16, 59% to 69% are in the two highest fifths
of the mean strength and 10% to 16% in the lowest.

### Opposite stimuli lose less

For BPTT the angle accuracy is 0.912 to 0.959 on the quarter of trials whose stimuli
are opposite, against 0.758 to 0.839 at 90° and 0.738 to 0.807 at 135°. The share of
trials nearer the target hardly differs: 0.993 to 0.999 for opposite stimuli, 0.986 to
0.993 at 90° and 0.992 to 0.999 at 135°. This is what an output between the two
directions gives: opposite directions cancel and leave the output pointing at the
stronger one.

### The unattended modality

The baseline's networks, by the strength difference in the unattended modality counted
toward the target (positive: the target is also the stronger stimulus there):

| Unattended difference | BPTT: accuracy | nearer | diagonal RFLO: accuracy | nearer | direct: accuracy | nearer |
|---|---|---|---|---|---|---|
| -0.64 | 0.882 | 0.998 | 0.871 | 0.997 | 0.831 | 0.993 |
| -0.32 | 0.873 | 0.998 | 0.868 | 0.998 | 0.783 | 0.984 |
| -0.16 | 0.869 | 0.999 | 0.850 | 0.998 | 0.735 | 0.975 |
| +0.16 | 0.843 | 0.997 | 0.814 | 0.996 | 0.642 | 0.940 |
| +0.32 | 0.839 | 0.995 | 0.804 | 0.996 | 0.579 | 0.912 |
| +0.64 | 0.797 | 0.988 | 0.741 | 0.986 | 0.443 | 0.800 |

The accuracy is lower when the unattended modality agrees with the attended one, in
these three networks and in the other fifteen. In the least-squares fit of the lean
toward the target (one intercept per attended difference, with the order of the
stimuli, their durations, the delay and the mean strengths as the other variables) the
coefficient of the unattended difference is negative in all 18 networks: -0.0040 to
-0.0326 per unit for BPTT, -0.0043 to -0.0475 for diagonal RFLO and -0.0279 to -0.2478
for direct. For scale, the lean of the baseline's BPTT network rises by 0.75 per unit
of the attended difference (0.721 at 0.16, 1.083 at 0.64), so its unattended
coefficient of -0.0227 is 3% of that. The baseline's direct network has -0.1431 against
a rise of 0.75 (0.652 at 0.16, 1.010 at 0.64), or 19%.

### Order, durations and the time since fixation went off

- **Order.** Whether the target is the first or the second stimulus changes BPTT's
  angle accuracy by 0.036 at most (0.850 against 0.814, η 0.03 seed 1; 0.857 against
  0.843 for the baseline).
- **Durations.** As a stimulus's duration goes from its 5th to its 95th percentile (6
  to 38 steps), the fit moves the lean toward the target by +0.01 to +0.08 for the
  target's duration under BPTT, and by +0.11 to +0.24 under direct. Under BPTT the
  other stimulus's duration moves it by +0.00 to +0.05 and the delay by -0.05 to 0.00.
- **Time.** BPTT's angle accuracy stays within 0.04 of its starting value up to 100
  steps after fixation goes off in the five tanh networks. In the ReLU network it falls
  from 0.81 to 0.74 in steps 80 to 99. Direct's falls from 0.70 to 0.59 there in the
  baseline.

### The local rules

Diagonal RFLO's networks sit within 0.03 of BPTT's angle accuracy in the tanh runs with
the hard bound (four networks), and their output is nearer the target in 98.8% to 99.8%
of trials: the same error, slightly more of it. With the soft bound and with ReLU the share nearer
the other stimulus rises to 2.7% and 5.9%. In the ReLU run its network gives the lowest
fifth of mean strengths at a difference of 0.16 a weight of 0.07 on the target: the
output is close to zero there.

`local_direct`'s networks in the tanh runs lose accuracy in three more ways. The output
is nearer the other stimulus in 2.4% to 15% of trials. The unattended modality moves
the lean 2 to 12 times more than under BPTT in the same run, and the target's duration
1.6 to 6 times more. The response fades after fixation goes off: by steps 80 to 99 the
angle accuracy has fallen from 0.70 to 0.59 in the baseline and from 0.61 to 0.54 in
the soft-bound run. All three are smaller in the three networks trained with
`--eta 0.03` than in the baseline: there the output is nearer the other stimulus in
2.4% to 3.0% of trials against 6.7%, and the accuracy falls by 0.00 to 0.07 by steps 80
to 99. In the ReLU run direct's network is level with BPTT's.

### A run's validation set against the new trials

The validation accuracy in a training log is counted on 384 trials (three batches) that
a training seed draws once, before its first step. `--validation-set` rebuilds that set
from the checkpoint. On it each of the 18 saved networks gives the last validation
record of its training log to the log's three decimals. That also checks that the
script loads, runs and scores a network as the training loop does.

| Setting | Rule | Own validation set, 384 trials | 20000 new trials | Difference |
|---|---|---|---|---|
| baseline | BPTT | 0.8064 | 0.8499 | -0.043 |
| | diagonal RFLO | 0.8253 | 0.8238 | +0.001 |
| | direct | 0.6268 | 0.6663 | -0.040 |
| η 0.03, seed 0 | BPTT | 0.8059 | 0.8373 | -0.031 |
| | diagonal RFLO | 0.8145 | 0.8332 | -0.019 |
| | direct | 0.7563 | 0.7789 | -0.023 |
| η 0.03, seed 1 | BPTT | 0.8436 | 0.8318 | +0.012 |
| | diagonal RFLO | 0.8110 | 0.8157 | -0.005 |
| | direct | 0.8014 | 0.7916 | +0.010 |
| η 0.03, λ 0.999 | BPTT | 0.8126 | 0.8294 | -0.017 |
| | diagonal RFLO | 0.7945 | 0.8233 | -0.029 |
| | direct | 0.7345 | 0.7662 | -0.032 |
| soft bound | BPTT | 0.7958 | 0.8091 | -0.013 |
| | diagonal RFLO | 0.7701 | 0.7643 | +0.006 |
| | direct | 0.5506 | 0.5707 | -0.020 |
| ReLU | BPTT | 0.7859 | 0.7913 | -0.005 |
| | diagonal RFLO | 0.6713 | 0.6892 | -0.018 |
| | direct | 0.7956 | 0.8038 | -0.008 |

The five runs of seed 0 have the same validation set, since their trial generators have
the same seed, and seed 1 has another. On seed 0's set the 15 networks score 0.019
lower on average than on the new trials, from 0.044 lower to 0.006 higher. On seed 1's
set the three networks score 0.012 higher, 0.005 lower and 0.010 higher.

Part of this is the make-up of the two sets. 34.4% of the trials of seed 0's set are at
the smallest difference, and 30.7% of seed 1's, against a third. Giving each validation
trial the accuracy the 20000 trials have at its difference, its fifth of mean strength
and its kind of pair (opposite or not) puts a BPTT network 0.011 to 0.015 lower on seed
0's set and 0.014 higher on seed 1's. This is a calculation on the `.npz` files of the
two sets, and the script does not print it. The rest is the particular trials. Over
random sets of 384 of the 20000 trials the angle accuracy of a BPTT network has a
standard deviation of 0.017 to 0.020, and 5% to 95% of the sets span 0.056 to 0.065
(0.821 to 0.877 for the baseline's).

Two comparisons change with the set. On its validation set the baseline's diagonal RFLO
network is 0.019 above its BPTT network, and on the new trials 0.026 below. The two
BPTT networks of η 0.03 differ by 0.0377 on their own validation sets (0.8059 for seed
0, 0.8436 for seed 1) and by 0.0055 on the new trials (0.8373 and 0.8318).

A batch is as long as its longest trial needs and every response lasts to its end. The
20000 trials have 146 steps and seed 0's validation set 137, so the responses of the
new trials are 9 steps longer. For a network whose accuracy falls through the response
that lowers the accuracy on the new trials.

## What this does not establish

- **Why the output follows the mean strength.** Nothing here looks inside the networks.
  One reading that fits the tables, not tested: each stimulus's direction reaches the
  output with a gain that follows that stimulus's own strength, and the comparison
  removes only part of the weaker one.
- **Whether more training or more layers sharpen the output.** No run here varies
  either. The four-layer run's BPTT validation accuracy over its last 10000 steps was
  0.845, against 0.815 for the baseline, and it saved no network.
- **Spread over seeds.** One seed per setting, two for η 0.03.
- **Noise.** The trials have no input noise. With noise, some of the trials counted as
  nearer the target would fall on the other side.
- **Why the unattended modality enters with a negative sign.**

## Consequences for comparing runs

- On this task the angle accuracy of a BPTT run measures how far the output commits to
  one direction at the smallest difference. The six BPTT networks differ by 0.06 in
  angle accuracy and by 0.007 in the share of trials nearer the target. The validation
  curve of a run does not separate the two.
- A validation accuracy carries the draw of its 384 trials: a standard deviation of
  about 0.02 for one network. Runs of one seed share the set and runs of different
  seeds do not. Two networks on one set are still compared on few trials: the
  baseline's BPTT and diagonal RFLO networks change order between their validation set
  and the new trials.
- The script scores the saved networks of a run and seed on 20000 trials in half a
  minute to a minute on a CPU node.

## Files and commands

The script writes to `scripts/analysis/contextdelaydm_errors/`, which git ignores: per
run and seed a log with every table (`<run>_seed<N>.log`), the trial table and
per-trial results of each rule (`.npz`), and a figure (`.png`). Only the baseline's
three files are kept there. Each of the other five commands below writes its files
again in half a minute to a minute.

The numbers for a run's validation set come from the same commands with
`--validation-set` added, which writes `<run>_seed<N>_validation.log` and `.npz` in a
few seconds. Those files were not kept either.

```bash
python scripts/analysis/contextdelaydm_errors.py dmpn_contextdelaydm1_20261201_224454_ebc133b7fe23
python scripts/analysis/contextdelaydm_errors.py dmpn_contextdelaydm1_20261202_180111_cbef9d114a5a
python scripts/analysis/contextdelaydm_errors.py dmpn_contextdelaydm1_20261202_180111_cbef9d114a5a --seed 1
python scripts/analysis/contextdelaydm_errors.py dmpn_contextdelaydm1_20261202_231903_d4ee1e2b3e31
python scripts/analysis/contextdelaydm_errors.py dmpn_contextdelaydm1_20261202_232351_92a4358c276e
python scripts/analysis/contextdelaydm_errors.py dmpn_contextdelaydm1_20261202_232118_25f8170e3e79
```

Usage of the script:
[analysis_scripts.md](analysis_scripts.md#where-the-angle-accuracy-of-contextdelaydm-is-lost).
