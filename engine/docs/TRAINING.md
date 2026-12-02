# Training — Online Learning, Offline Consolidation, and the Hybrid Loop

> For the experiments, abandoned approaches, and superseded hyperparameter values that
> led here, see `docs/history/TRAINING_HISTORY.md`.

## Overview

Leaf has two complementary NNUE training modes that together form the **hybrid loop**:

- **Online learning — TDLeaf(λ).** A temporal-difference reinforcement-learning
  algorithm adapted for minimax search (Baxter, Tridgell, and Weaver, 2000). While the
  engine plays games (self-play or otherwise), it uses the game result and the sequence
  of NNUE evaluations at PV leaf positions to form TD errors, then backpropagates those
  errors through the NNUE network to update weights after every game. See
  [Online Learning — TDLeaf(λ)](#online-learning--tdleafλ) below.
- **Offline consolidation — batch training.** Supervised training on quiet-position
  corpora harvested from root **and** leaf positions in games the engine has already played (`--batch-train`),
  extracting the full information content of those games with multi-epoch, shuffled,
  all-layer gradient descent — something online TD's single, in-order pass through each
  game cannot do. See
  [Offline Consolidation — Batch Training](#offline-consolidation--batch-training) below.
- **The hybrid loop** ties the two together: online self-play generates games and
  learns as it goes; offline consolidation re-extracts everything from those games with
  many epochs of shuffled gradient descent; the consolidated net re-enters online play
  to generate better games than the last cycle. `scripts/train.py` drives one full
  iteration of this loop end to end. See
  [The Hybrid Loop Workflow](#the-hybrid-loop-workflow--scriptstrainpy) below.

Both modes are built into any `NNUE=1 TDLEAF=1` binary:

```sh
perl comp.pl <version> NNUE=1 TDLEAF=1
```

All learning code is gated by `#if TDLEAF`; when `TDLEAF=0` (default) no overhead is added.

> **Protocol support — both xboard/CECP and UCI.**
> Under xboard/CECP the learning hooks run inside `make_move()` and the game
> result arrives via the protocol `result` command. Under UCI (the default for
> `match.py` / fastchess training runs) there is no protocol result command;
> `uci_finish_game()` derives the outcome via `tdleaf_self_adjudicate()` —
> terminal-position checks (mate / stalemate / 50-move / 3-fold / insufficient
> material) with a score-history fallback mirroring cutechess/fastchess
> adjudication defaults. Ambiguous outcomes (e.g. time forfeits) skip learning
> rather than guess.

---

## Quick Start

The easiest way to run one full hybrid-loop iteration against an existing net — online generation, offline
consolidation, and a gauntlet, in one command — is `scripts/train.py`:

```sh
cd learn/
python train.py --tag iter1 --games 400000 --depth 8 \
    --state <net>.tdleaf.bin --recompile --bt-K 220 --bt-threads 8 \
    --gauntlet-epochs --gauntlet Leaf_vclassic_eval
```

See [The Hybrid Loop Workflow](#the-hybrid-loop-workflow--scriptstrainpy) below, and
`SCRIPT_USE.md` for the full option table.

Manual online-training workflow (what `train.py` automates), including initialization of a fresh net.  The supported generation path is the **actor/learner split** (`scripts/selfplay_run.py`): frozen actors emit `.tdg` trajectories and one learner owns the optimizer.

All of this runs **from `engine/learn/`** — training binaries are built and run
there, never in `run/` (see "The `run/` invariant").

```sh
# 1. Build a training binary, in learn/ where it will run
perl comp.pl train_hl_a NNUE=1 NNUE_NET=nn-fresh.nnue TDLEAF=1 OVERWRITE

# 2. Initialize a fresh network (default material values baked into PSQT).
#    Use --init-nnue-noprior for uniform 100 cp instead.  Delete any stale companion
#    .tdleaf.bin FIRST — --init-nnue refuses to run when one already exists.
./Leaf_vtrain_hl_a --init-nnue --write-nnue nn-fresh.nnue

# 3. Run actor/learner self-play.
#    Actors are frozen (TDLEAF_FREEZE=1) and the learner runs --refresh-scores;
#    fixed depth with no early adjudication provides the best learning targets.
python3 selfplay_run.py --binary Leaf_vtrain_hl_a --epd training_openings.epd \
    --actors 8 --depth 8 --games-per-actor 1000 --total-games 100000 \
    --traj-dir traj_run1 --refresh-scores
```

The steps above place the learned delta values in nn-fresh.tdleaf.bin, loaded alongside nn-fresh.nnue in future training rounds.  For a statistical and graphical analysis of the learned values use

```sh
# Analyze current state of the learned values
python compare_nnue_learning.py nn-fresh.nnue nn-fresh.tdleaf.bin

# To run another learning round that builds upon the same net, just repeat the
# selfplay_run.py command — training picks up from nn-fresh.tdleaf.bin.
```

The learner can optionally dump root and leaf node training corpora (.tsv files) for offline training by setting `TDLEAF_DUMP_TSV` in its environment:

```sh
TDLEAF_DUMP_TSV=iter2 python3 selfplay_run.py --binary Leaf_vtrain_hl_a ...
```

writes two per-process files at game end:  `iter2.<pid>.root.tsv`  and `iter2.<pid>.leaf.tsv`.  See [Offline Consolidation — Batch Training](#offline-consolidation--batch-training) below for how to use training corpora for offline training.

---

## Online Learning — TDLeaf(λ)

### Material Representation — Pure-PSQT

**The bucketed PSQT is the only trainable material channel.** There is no separate
dense piece-value channel and no gauge-anchoring machinery in the current codebase —
both were fully removed (Phase B of the pure-PSQT mainstreaming effort; see
`docs/history/TRAINING_HISTORY.md` for why they existed and why they were deleted
rather than merely disabled). Relevant defaults (`src/define.h`):

- `NNUE_FIXED_PIECE_VALUES 1` — search keeps classical `value[]`
  (`P=100 N=380 B=400 R=600 Q=1200`). `nnue_extract_piece_values()` still computes the
  PSQT-implied values for the startup banner, but **report-only**; it does not overwrite
  `value[]`.

Seed a run with `--init-nnue-classical` (classical material + phase-interpolated
piece-square tables baked into PSQT) or `--init-nnue-noprior` (uniform 100 cp).

#### Why no gauge anchoring is needed

The old gauge machinery (pin + mean-centering + dw-centering + slot-mean recentering)
existed because PSQT and a separate dense `piece_val` channel **redundantly** encoded
material level — a gauge null direction that the multi-writer merge protocol could
amplify geometrically. With `piece_val` gone there is exactly **one** material
channel: no null direction, nothing for the merge to amplify. Absolute scale is
loss-anchored via `TDLEAF_K = 220 cp` under outcome-dominated λ-return targets.

**Validation (multi-writer merge smoke test, 2026-07-07, run before the removal was
finalized):** the pure-PSQT run was effectively single-lineage, so the one thing 500k
games never exercised was the concurrent merge path that historically drove gauge
blow-ups. 8000 games of two concurrent writers sharing one `.tdleaf.bin` (depth 6,
balanced self-play) showed the extracted pawn value pinned at 100 cp across every
merge cycle (sub-cp drift, below rounding) and FC bias means converging and
plateauing rather than accumulating. No accelerating drift → the merge path needs no
restored centering.

Measured *cosmetic* drift over long training: extracted pawn 100→107 cp per 500k online
games (+7 cp more per 4 offline epochs) — slow, and cosmetic because search piece values
are fixed by `NNUE_FIXED_PIECE_VALUES`. Note `TDLEAF_SCORE_CLIP_PAWNS` is in units of
`max(value[PAWN], 100 cp)`; with fixed classical values this stays 100 cp exactly, so the
clip does **not** stretch as extracted pawn drifts.

> **⚠️ Do NOT freeze PSQT.** PSQT freezing was tried and fails catastrophically,
> ~−200 Elo — do not re-attempt it. Full failure-mechanism writeup in
> `docs/history/TRAINING_HISTORY.md`.

> The retired dense-piece-value channel and its gauge-anchoring machinery — including
> why it was needed and how it worked — are documented in full in
> `docs/history/TRAINING_HISTORY.md`. Both were deleted from the codebase (not merely
> disabled by a flag) in Phase B of the pure-PSQT mainstreaming effort.

---

### Algorithm

For a game of T half-moves:

- `d_t` = sigmoid of the **NNUE static evaluation at the PV leaf position** at ply t,
  from White's perspective:
  `d_t = 1 / (1 + exp(-score_white_t / K))`, K = 220 cp.
- `z` = game result from White's perspective: 1.0 = White wins, 0.5 = draw, 0.0 = Black wins.

**Temporal difference errors (backward view):**

```
e_{T-1} = z - d_{T-1}
e_t     = clip(d_{t+1} - d_t) + λ * e_{t+1}     for t = T-2 … 0
```

where `clip(d_{t+1} - d_t)` applies proportional scaling when the white-POV score
change between consecutive moves exceeds `TDLEAF_SCORE_CLIP_PAWNS × max(value[PAWN], 100 cp)`
— see [Horizon Noise Mitigation](#horizon-noise-mitigation) below.

**Weight update (gradient ascent on prediction accuracy):**

```
Δw = α * Σ_t  e_t * ∇_w d_t
```

where `∇_w d_t = d_t * (1 - d_t) / K * ∇_w score_t`.

Defaults: `λ = 0.985` **per game-ply** (the trace applies `λ^dply` where `dply` is
the game-ply gap between consecutive records — 2 in the two-process harness, since
the engine records only its own moves; 1 under internal self-play, so one λ expresses
the same real-game horizon in both modes), `K = 220 cp`. 0.985 (down from an earlier
`√0.98 ≈ 0.98995`) was chosen from offline batch-training convergence testing — close
enough to the prior default that the same constant is now used everywhere, online and
offline alike. For the
calibration methodology and the reusable workflow to recalibrate either value in the
future, see [Recalibrating K/λ](#recalibrating-kλ-reproducing-the-analysis) below; for
how the current values were derived and revised over time, see
`docs/history/TRAINING_HISTORY.md`.
Gradient updates use Adam with per-weight LR decay; see [Adam Optimizer](#adam-optimizer) below.

**Key design choice:** `d_t` is computed from `nnue_evaluate()` (direct static eval of the
PV leaf), not from the search score propagated from the root. This ensures the sigmoid
value and the forward-pass gradient are computed from the same NNUE evaluation of the same
position, making the gradient self-consistent.

---

### Scope: All NNUE Weights Are Trained

| Layer | Parameters | Notes |
|-------|-----------|-------|
| FC0 weights/biases | 1,024×16 int8 + 16 int32, ×8 stacks | Quantized int8, float shadow |
| FC1 weights/biases | 32×32 int8 + 32 int32, ×8 stacks | Same |
| FC2 weights/bias   | 32 int8 + 1 int32, ×8 stacks | Same |
| FT biases          | 1,024 int16 | Dense update; static float shadow (4 KB) |
| FT weights         | 22,528×1,024 int16 | Sparse update; float shadow on heap (~92 MB) |
| PSQT weights       | 22,528×8 int32 | Sparse update; float shadow (~720 KB) |

FT weights and PSQT are updated sparsely: only the ~30–60 feature rows active at each
leaf position are touched. `ft_dirty[FT_INPUTS]` tracks which rows received gradient
during the game; only dirty rows are scanned in `nnue_apply_gradients`.

FT biases are updated densely every game (all 1,024 values): the gradient is the sum of
`g_acc[persp][d]` across both perspectives.

There used to be a fourth, densely-updated material channel (`piece_val[6]`, one value
per piece type) alongside PSQT, but it — and the gauge-anchoring machinery it needed —
was fully removed from the codebase; see
[Material Representation — Pure-PSQT](#material-representation--pure-psqt) above and
`docs/history/TRAINING_HISTORY.md` for why.

---

### Adam Optimizer

`nnue_apply_gradients()` uses AdamW with a fixed learning rate (constant after warmup).

#### Algorithm

For each weight parameter w with accumulated gradient g and update count cnt:

```
t   ← t + 1                               (global session step counter)
m   ← β₁ m + (1−β₁) g                    (first moment)
v   ← β₂ v + (1−β₂) g²                   (second moment)
eff_t = cnt + 1                            (per-weight update count)
m̂   = (eff_t ≥ 20) ? m : m / (1 − β₁^eff_t)   (bc1 skipped when negligible)
v̂   = v / (1 − β₂^eff_t)                 (bc2 always applied)
Δw  = −LR0 × m̂ / (√v̂ + ε)
w   ← w + Δw − λ × LR0 × w              (AdamW weight decay, weights only)
cnt ← cnt + 1
```

Bias correction uses per-weight `eff_t = cnt + 1` rather than the global `t_adam`.
bc1 (β₁=0.9) is skipped at cnt≥20 because 0.9²⁰ ≈ 0.12, making bc1 ≈ 0.88 (close
to 1). bc2 (β₂=0.999) is **always** applied: 0.999²⁰ ≈ 0.98, so bc2 = 0.02 at
cnt=20 — skipping would give ~7× oversized steps. FT RMSProp retains global bc2
(from `t_adam`) because sparse features (~8 updates/5000g) need the growing global
correction.

#### Per-Layer Configuration

LRs follow the "0.001 × median(|w|)" heuristic measured on `nn-ad9b42354671`. Median
weight magnitudes (per section): FC0 weights ≈ 4, FC1 weights ≈ 9, FC2 weights ≈ 68,
FC biases ≈ 1500 (int32 scale), FT weights ≈ 16, FT biases ≈ 51, PSQT ≈ 13343.

| Layer | Update Rule | LR0 | Notes |
|-------|-------------|-----|-------|
| FC0 weights | Full Adam | `TDLEAF_ADAM_LR0 = 0.00035` | Float shadow clamped to ±127 after each update.  Recalibrated from this net's own shadows (stationary, RMS ≈ 3.88) rather than inherited Stockfish statistics |
| FC1 weights | Full Adam | `TDLEAF_ADAM_FC1_LR0 = 0.00125` | Split from FC0: fc1_w is NOT stationary (RMS 3.0 → 6.7), so it has no fixed magnitude to calibrate against |
| FC2 weights | Full Adam | `TDLEAF_ADAM_FC2_LR0 = 0.0175` | Separate LR — 32→1 fan-in gives FC2 weights ~14× the leverage and ~14× the median magnitude of FC0/FC1 |
| FC0/FC1/FC2 biases  | Full Adam | `TDLEAF_ADAM_FC_BIAS_LR0 = 0.375` | Int32 scale; separate from int8-scale FC weights |
| FT weights | RMSProp (per-weight v, no m) | `TDLEAF_ADAM_FT_LR0 = 0.00375` | Sparse update; per-session warmup damps first 100 steps |
| FT biases  | Full Adam | `TDLEAF_ADAM_FT_BIAS_LR0 = 0.005` | Hedged below the median-rule value to limit dying-ReLU risk from update-frequency asymmetry |
| PSQT       | Full Adam | `TDLEAF_ADAM_PSQT_LR0 = 3.25` | Int32 scale; the sole material channel |

#### Why a Separate PSQT LR0?

Adam normalises gradient magnitude: the effective per-step size in weight-space is
approximately ±LR0 per update, independent of the raw gradient magnitude. PSQT
weights are at int32 scale (median |w| ≈ 13343) while FC weights are at int8 scale
(median |w| ≈ 5 for FC0/FC1) — a ratio of ~2600×. Using the same LR0 for both caused
PSQT to change negligibly relative to its baseline scale. `TDLEAF_ADAM_PSQT_LR0 = 3.25`
keeps PSQT's per-step fractional change matched to the other sections.

**Two kinds of section, and only one obeys a magnitude rule.**  `fc0_w`, `ft_w`
and `psqt_w` are STATIONARY — 99.99% of the parameters, scale fixed by the init
constants and unmoved across 7M games — so "LR as a fraction of typical weight"
is well defined and all three are held to one ratio.  `fc2_w` and the five bias
sections are SCALE-FINDING: they initialise at or near zero and spend the run
finding their own scale, so their LR is a growth rate and a fixed absolute LR
self-anneals.  **Never recalibrate a scale-finding section against its converged
magnitude** — sizing the FC biases off `fc0_b ≈ 1400` would give a fresh net a
bias LR that cannot move a section sitting at zero.  Measure on the FP32 shadows
(`.tdleaf.bin` values carry `TDLEAF_SCALE = 128`) over TOUCHED weights, never on
the rounded, structurally padded `.nnue`.

#### Why a Separate FT Bias LR0?

FT biases are updated densely (~200 times per game), while FT weights are updated
sparsely (~8 per 5000 games for a typical feature row). Without a hedged LR, biases
race ahead of weights: they drift strongly negative before FT weights have learned
useful features, suppressing SqrCReLU activations and causing dying-ReLU.
`TDLEAF_ADAM_FT_BIAS_LR0 = 0.005` is hedged below the magnitude-rule value to
limit that drift without freezing adaptation.

#### Adam step clipping

`TDLEAF_ADAM_STEP_CLIP = 30.0` bounds the unit-less Adam step
`|m_hat / sqrt(v_hat)|` (or `|g / sqrt(v_hat)|` for FT's RMSProp path) before the
LR multiply. Uniform across categories — Adam is scale-normalised by design, so a
single threshold catches the rare-feature pathology where a low running `v` makes a
normal gradient produce an oversized parameter change. Per-category max-step and
clip counts are logged when built with `-D TDLEAF_LOG_STEP_CLIPS=1`.

#### Per-session FT warmup

Beyond the global `TDLEAF_ADAM_WARMUP = 100` (keyed on the session clock after
`--opt-reset`, else on the persisted `t_adam` — so it is inert on an established
net and fires on a fresh `--init-nnue` one), FT updates use an additional
per-session ramp `TDLEAF_FT_SESSION_WARMUP = 100`. This damps FT-weight updates
during the `v_ft_w` accumulation phase at every restart, regardless of whether `v`
was loaded from disk — protecting freshly-zeroed (cold) FT rows from oversized
first-batch steps.

#### Why Float-Shadow Clamping for FC0/FC1/FC2?

FC0, FC1, and FC2 all use int8 quantized inference weights clamped to ±127 on
requantization. Without a matching clamp on the float shadow, Adam can push
`w_f32` arbitrarily beyond ±127 while the inference weight is stuck at the boundary.
These "zombie weights" accumulate gradient updates with zero effect on the network.
After each weight update, `w_f32 = clamp(w_f32, −127, 127)` keeps the float shadow
aligned with the int8 inference space. The clamp is applied uniformly to FC0, FC1,
and FC2.

#### Persistent v and m

**Second-moment arrays (`v`) and `t_adam`** are persisted to `.tdleaf.bin` (v6+) so that
Adam's gradient scale knowledge survives across sessions. Without this, every restart
cold-starts with `v=0`, causing the first ~20 Adam steps to use poorly-scaled learning
rates until v accumulates a reliable variance estimate.

**First-moment arrays (`m`, momentum)** are persisted to `.tdleaf.bin` (v7+). Persisting
m eliminates a slow or negative Elo trend observed at the start of every training session:
without m, the optimizer has no directional bias and early gradient noise can push weights
the wrong way for thousands of games before a consistent signal accumulates. With m
restored, the optimizer continues in the learned gradient direction from the previous session.

**Adam v/m persistence (single writer):** the learner writes the in-memory v and m
arrays to `.tdleaf.bin` directly, so a reload continues from the exact optimizer state.
(Legacy multi-writer builds merged concurrent writers' Adam state on save — `max(v_file,
v_local)` for v and `(m_file + m_local)/2` for m; that cross-writer merge was removed in
the Phase-3 cleanup along with the rest of the delta-merge machinery, since the
actor/learner learner is the sole writer.)

**FT weight v and m are NOT persisted** — v is ~92 MB (too large), and FT weight updates
are sparse enough (~3–50 per weight over 190k games) that v barely converges before process
restart. FT weights use RMSProp (no m array), so FT weight m does not exist.

**FT bc2 cold-start fix:** Because `v_ft_w` is zeroed at every startup, using the global
`t_adam` (persisted and large) for FT's bc2 would give `bc2≈1` while `v=0`, producing
`sv = sqrt(0/1+ε) = ε` and step sizes ~31× too large on the first batch — destroying
previously learned FT weights. The fix: FT uses `min(t_adam, t_ft_session)` for bc2,
where `t_ft_session` is a session-local counter starting at 0 on every process launch.
This gives standard Adam bias correction for the fresh v regardless of how large t_adam is,
keeping first-step magnitude at the intended ±LR0.

The per-weight `cnt` arrays (which are also persisted) track update history for
per-weight bias correction and monitoring.

#### Hyperparameters (`src/tdleaf.h`)

| Constant | Value | Notes |
|----------|-------|-------|
| `TDLEAF_ADAM_LR0` | 0.00035 | FC0 weights (int8 scale; stationary, RMS ≈ 3.88) |
| `TDLEAF_ADAM_FC1_LR0` | 0.00125 | FC1 weights (int8 scale; NOT stationary, RMS 3.0 → 6.7) |
| `TDLEAF_ADAM_FC2_LR0` | 0.0175 | FC2 weights (int8 scale; median \|w\| ≈ 68 — final 32→1 layer) |
| `TDLEAF_ADAM_FC_BIAS_LR0` | 0.375 | FC0/FC1/FC2 biases (int32 scale; median ≈ 1500 across stacks) |
| `TDLEAF_ADAM_FT_LR0` | 0.00375 | FT weights (sparse; int16 scale; median \|w\| ≈ 16) |
| `TDLEAF_ADAM_FT_BIAS_LR0` | 0.005 | FT biases (hedged below 0.001×median to limit dying-ReLU risk) |
| `TDLEAF_ADAM_PSQT_LR0` | 3.25 | PSQT (int32 scale; median ≈ 13343) |
| `TDLEAF_ADAM_BETA1` | 0.9 | First-moment decay (FC weights/biases, FT biases, PSQT) |
| `TDLEAF_ADAM_BETA2` | 0.999 | Second-moment decay (all layers) |
| `TDLEAF_ADAM_EPS` | 1e-12 | Numerical floor in denominator.  Lowered from 1e-8 on 2026-09-12: at 1e-8 it gated the low-gradient tail out of Adam's normalisation, making the optimizer sensitive to accumulated gradient SCALE.  Do not raise it, and do not push it much lower — `-ffast-math` makes `v == 0` reachable |
| `TDLEAF_ADAM_STEP_CLIP` | 30.0 | Bound on unit-less Adam step `\|m_hat/sqrt(v_hat)\|` before LR multiply; uniform across categories |
| `TDLEAF_ADAM_WARMUP` | 100 | Linear LR warmup over first N Adam steps, ALL categories.  Counted in STEPS, so its length in GAMES scales with the batch — 100 steps is 5,000 games at batch 50.  Keyed on the session clock after `--opt-reset`, else on persisted `t_adam`, so it is inert on an established net and fires on a fresh `--init-nnue` one |
| `TDLEAF_FT_SESSION_WARMUP` | 100 | Per-session FT LR ramp over first N steps of each restart; keyed on `t_ft_session` (not persisted) |
| `TDLEAF_BATCH_SIZE` | 50 | Mini-batch: accumulate gradients across N GAMES before each Adam step.  Compile-time overridable via `TDLEAF_BATCH_SIZE_DEFAULT` |
| `TDLEAF_WEIGHT_DECAY` | 1e-4 | AdamW decoupled weight decay coefficient (FC + FT weights only) |
| `TDLEAF_GRAD_CLIP_NORM` | 2.0 | Global gradient L2 norm clip threshold; 0 = disabled.  Gradients are SUMMED across the batch so the accumulated norm grows as √B — rescale with √B if the batch changes, and check the `TDLeaf clip stats` fire rate |
| `TDLEAF_MIN_PLIES` | 8 | Skip games with fewer recorded TDLeaf plies than this |
| `TDLEAF_MIN_PLIES_REP` | 40 | Skip 3-fold repetition draws with fewer plies than this |
| `TDLEAF_SCORE_CLIP_PAWNS` | 1.0 | Clip threshold for inter-ply score-change attenuation: `score_clip_cp = SCORE_CLIP_PAWNS × max(value[PAWN], 100 cp)`. With PAWN fixed, the threshold is effectively constant at 100 cp. Set to a large value to disable |
| `TDLEAF_ID_VAR_SIGMA2` | 10000 cp² | Iterative-deepening stability weight: `id_weight = 1 / (1 + id_score_variance / SIGMA2)`. Larger values are more tolerant of ID score instability. Set to a large value to disable |

All of the above are **compile-time constants in `src/tdleaf.h`** — change them
there and rebuild.  There is no runtime override: the `TDLEAF_LR_{FC,FC2,FC_BIAS,FT,FT_BIAS,PSQT}`
multipliers and `TDLEAF_FREEZE_PASSTHROUGH` were removed in simplification Phase 1,
and a TDLEAF binary now **hard-errors at startup** on any `TDLEAF_*` environment
variable outside its allowlist (see [Diagnostic Flags](#diagnostic-flags) below).

`TDLEAF_BATCH_SIZE = 50`, and it is measured rather than inherited — but read the
history before changing it, because the line was closed once at a different value.
6.15–6.16 rated *leg total* at matched GAMES and found an optimum at 8.  7.15
re-rated *handoff damage* at matched Adam STEPS and found −140.6 (B=8) → −76.6
(B=32) → −94.3 (64), i.e. **8 → 32 = +64.0 ± 12.9, 5.0σ** — the first knob in
Parts 6–7 to survive a controlled measurement.  What separated them: matching
steps rather than games, and `TDLEAF_ADAM_EPS` going 1e-8 → 1e-12, which removed
the optimizer's sensitivity to the accumulated gradient scale that batch size
moves as √B.  50 sits in the flat 32–64 band and agreed with an independent
fresh-net run.  ⚠️ 7.15 rated **damage, not leg yield**, and 6.16's batch-16 arm
cut damage 4× while making the loop *worse* — so if you sweep this, rate a full
leg, not the excursion.  Compile-time overridable: `TDLEAF_BATCH_SIZE_DEFAULT=N`.
Set `TDLEAF_BATCH_SIZE = 1` to restore per-game Adam steps.
Set `TDLEAF_ADAM_WARMUP = 0` to disable warmup.
Set `TDLEAF_WEIGHT_DECAY = 0.0` to disable weight decay.
Set `TDLEAF_GRAD_CLIP_NORM = 0.0` to disable gradient clipping.
Set `TDLEAF_ADAM_STEP_CLIP` to a very large value to effectively disable step clipping.

---

### Mini-Batch Gradient Accumulation

By default (`TDLEAF_BATCH_SIZE=50`), gradients are accumulated across 50 games before
a single Adam step is applied.  Note the batch counts **games, not records**, so a
games-matched comparison is automatically steps-matched — and anything that changes
how many records a game contributes (e.g. `TDLEAF_LEAF_MATCH_CP`) does not change
the step count. This gives the optimizer a more reliable gradient signal
per step, reducing single-game noise that otherwise causes Adam's first moment to chase
stochastic fluctuations.

#### How it works

1. `tdleaf_update_after_game()` calls `tdleaf_accumulate_game()` on every game but only
   calls `nnue_apply_gradients()` + `nnue_requantize_fc()` + save when the batch counter
   reaches `TDLEAF_BATCH_SIZE`.
2. `tdleaf_flush_batch()` applies any pending partial batch at session end (program exit
   or weight export), preventing gradient loss.

#### Trade-offs

- **Pro:** each Adam step uses ~50× more gradient data, improving signal-to-noise ratio.
- **Pro:** file I/O reduced by ~50× (one write per batch instead of per game).
- **Con:** weight updates are delayed by up to `BATCH_SIZE-1` games (negligible in practice;
  the delay is a few seconds at typical game durations).

Set `TDLEAF_BATCH_SIZE = 1` to restore the original per-game update behaviour.

---

### Sparse online updates (experimental, branch `sparse-online-updates`)

**The question.**  A human takes one or two strong lessons from a game; the
gradient step applies every component the batch offers and relies on repetition
to cancel the noise.  Does an online step that applies only its most *robust*
components learn more per game?  Learner-only, all off by default — off, the
apply path is the unchanged `nnue_apply_gradients` (verified bit-identical).

| flag (learner; also `selfplay_run.py` / `train.py`) | variant | rule |
|---|---|---|
| `--sparse-snr F` | 1 — reliability over time | apply only the top fraction F of each section's touched weights, ranked by Adam's signal-to-noise \|m̂\|/√v̂ |
| `--sparse-agree TAU` | 2 — agreement across games | apply only weights whose per-game gradient signs agree: \|#pos − #neg\| ≥ TAU × denominator |
| `--sparse-agree-min N` | variant 2 denominator | 0 (default) = games in the batch (a strict AND-mask, Parascandolo et al. 2020); N > 0 = max(games touching the weight, N) |
| `--sparse-z K` | 1z — reliability, tested against noise | apply only weights whose \|m̂\|/√v̂ beats zero-mean iid noise at K σ (two-sided tail erfc(K/√2)) **for that weight's update count** |
| `--sparse-shrink Z0` | soft 1z — shrink instead of cut | scale every step (and its weight decay) by max(0, 1 − (Z0/z)²), z the session score in noise σ for the weight's update count (z = 3 × score / the count's 3σ threshold); Z0 = 1 is the positive-part James–Stein factor |

All set = all tests must pass.

**Why a count-aware cutoff (2026-11-15).**  The score |m̂|/√v̂ has a natural noise
scale: for zero-mean iid gradients it is half-normal with σ = √((1−β1)/(1+β1)) =
0.229 in steady state, and far wider for a weight with few updates (the K=3
threshold is 1.00 / 0.84 / 0.67 / 0.69 at 1 / 10 / 60 / 2048 updates).  The
learner builds these thresholds at start from a fixed-seed simulation of its own
bias-corrected score (100k trials, n = 1..2048).  Measured on saved states
(`m260929` probes and legs): in every **dense** section — FC0, FC1, FC2, the FC
biases, the FT biases — the score distribution *is* the noise distribution
(median 0.15, p90 0.38, p99 0.59 against 0.154 / 0.377 / 0.590), so a percentile
cut there selects noise; **PSQT** carries real excess, ~10× the noise rate above
0.5 in rows with tens to hundreds of updates and 2–3× in common rows.

**Hard mask vs soft shrinkage on a YOUNG net (2026-11-30).**  From the material
init (`m261130.nnue`, byte-identical to `m260929.nnue`), 100k online-only games at
depth 6, rated at depth 8 / 4000 games: plain −210.5 vs `classic_eval`,
`--sparse-shrink 1` −302.9, `--sparse-z 2` −320.1; head-to-head shrink vs plain
−70.0 ± 4.7, z2 vs plain −113.5 ± 5.0, shrink vs z2 +41.3 ± 4.5.  On a young
net, where most gradient components carry real signal, learning tracks how much
of the step is applied (plain 100% > shrink ~20% effective > z2 ~7%); on the
mature `m260929` net the 3σ mask turned a −10 online phase into +17.8.
Matched-step controls (plain at the same effective `--lr-scale`) decide whether
the selection itself matters beyond the smaller step.  With shrink on, the
learner also prints `shrink effective %`: the summed step scale over the touched
weights, per section.

**Telemetry** (learner stderr, after the first step and every 20): the kept
share per section, then per section this step's median / p90 score and the
window's share beating noise at 2σ and 3σ for its update count (noise alone:
4.55% / 0.27%), and for FT weights and PSQT the 3σ share split by update count
(< 60, 60–2047, ≥ 2048).  FT weights are scored on the session first moment, so
they read low for the first ~10 touches of a session; and a session that starts
from an offline-trained state carries the offline trainer's first moment for
its first ~20 steps, which inflates the early dense-section scores.  Each section is ranked separately (FC0, FC1,
FC2 weights; the three FC bias sets; FT weights; FT biases; PSQT).  A masked
weight still updates its moments and count — so a lesson that keeps recurring
passes later — but gets no step and no weight decay.

Mechanics (`nnue_training.cpp`, `nnue_apply_gradients_sparse`):

- **Variant 1** computes every touched weight's Adam step first, then applies
  only those above the section's (1 − F) quantile of |step| = |m̂|/√v̂.  FT
  weights use RMSProp (no persisted first moment), so a **session-only** FT
  first moment (~92 MB, never saved) is kept just for the score; it is
  bias-corrected by v's sample count, so a warm row reads low for its first ~10
  touches of a session.  The FT step itself is the usual g/√v̂.
- **Variant 2** accumulates each game into a scratch gradient buffer
  (`nnue_sparse_game_buf`), counts each weight's gradient sign at game end
  (`nnue_sparse_game_end`), then merges the game into the batch sum.  Summing
  per game changes floating-point order, so variant 2 is not bit-comparable to a
  plain run even at a vanishing threshold.
- The learner prints `sparse: kept % of touched` per section after the first
  step and every 20 steps.

Verified on 199 actor games from `m260929-9e6g-cons6` (depth 5): `--sparse-snr 1.0`
(keep all) reproduces the plain step with FT, PSQT and every bias bit-identical
and the weight-decayed FC weights within 3 ulps after one step (compiler
contraction of `lr·step + decay` under `-ffast-math`); under `--sparse-snr 0.1`
every moved FT weight equals the plain step's value exactly and masked weights do
not move.  Learner cost: at most +26% (both variants), ~70 games/s against the
~7.5 games/s 14 depth-8 actors produce.

⚠️ **The strict AND-mask nearly freezes FT and PSQT.**  At TAU 0.2 (net agreement
from ≥10 of 50 games) it kept 21–37% of FC weights but 0.2% of FT and 0.1% of
PSQT on the test set: most piece-square features appear in only a few games per
batch.  That is itself a confound — PSQT carries the largest share of the mature
online damage (`Learning_Investigation.md` §1 X) — so read a variant-2 arm
against a PSQT-frozen control, or use `--sparse-agree-min` to judge FT/PSQT by
the games that actually touch them.

**Legs without an offline phase — `train.py --no-offline`.**  On
`m260929-9.5e6g-z3` the online phase gained (+7.8 head-to-head vs its parent)
and the offline phase lost (ladder −9.2 / −10.3, rejected).  `--no-offline`
generates, then promotes the post-online net as the final — no corpus assembly,
no training — and still runs the tdleaf/final gauntlets (one set, reused),
the continuity match and the sidecar (`offline_skipped: true`, `epochs: 0`,
`picked_epoch: 0`).  The raw dumps are still written and kept, so a later
`--consolidate` window can use the leg.  With `--ladder N` it gives a rateable
trajectory of the online phase (`<tag>_work/<tag>-ladder-<N>g.nnue`).

---

### Online rate schedule — reduce on plateau (`--lr-sched`, branch `sparse-online-updates`)

**Why.**  Online-rate probes on `m260929` (100k online-only games each, rated at
depth 8 / 4000 games): from the material init the best `--lr-scale` is **4–8**
(rate 1 / 2 / 4 / 8 / 16 = 0 / +42 / +98 / +87 / +35 Elo vs rate 1); from
`9e6g-cons6` at 9M games it is **0.015–0.05** (+23.5 / +18.7 vs the start net,
where rate 1 loses −13.5 / −5.7).  The best rate falls ~200× over a chain's
life, and the single shared rate of 1.0 is wrong at both ends.  Neither the
gradient noise scale (`--noise-scale`; flat after 1M games) nor the headroom
(search-vs-static outcome R² gap; flat ~0.05, then larger) falls with it.  What
does flatten is learning **progress**: the leaf statics' calibrated outcome R²
rose ~0.01 per 500k-game leg at 2–3M games and ~0 after 6M.

**Rule** (learner, `tdleaf.cpp`): per window of `--lr-sched-window` games
(10000), the outcome R² of the training records' leaf statics (best of K ∈
125…300, so eval-scale drift does not move it).  Every `--lr-sched-every` (10)
windows, once `--lr-sched-min-windows` (30) have accumulated this session, fit
the R² slope over the session's windows; when there is **evidence of a
plateau** — slope + `--lr-sched-t` (2.0) × SE below `--lr-sched-delta` (0.0002
R² per 10k games, m260929's progress rate at 3M games) — multiply the rate by
`--lr-sched-factor` (0.5), not below `--lr-sched-floor` (0.005), and clear the
history.  A significantly negative slope qualifies too.  The first version cut
*unless progress was proven* (t ≥ 2); on a fresh net, whose self-play R²
oscillates as its play changes, it cut 5 → 2.5 at 50k games with the slope
still +0.001 per 2.5k-game window (t 1.58), against probes that put the best
first-100k rate at 4–8.  Noise must delay a cut, not cause one.  Checked on the
dumps: m260929-3e6g keeps at 30–49 windows (t 3.5–4.2); 6e6g keeps at 30 and
cuts at 40 (upper bound 0.000195 < 0.0002).  For 100k-game legs use shorter
windows, e.g. `--lr-sched-window 2500 --lr-sched-min-windows 20
--lr-sched-every 4`.  History is per session
(per leg): a leg's offline phase or a consolidation makes R² jump between
sessions, which would mask a plateau — so at most ~one cut per 500k-game leg.
Window noise measured on the dumps: R² sd ≈ 0.0045 per 10k games; a
+0.0002/window slope (3M games) needs ~30–50 windows to see.

**Chaining** (`train.py --lr-sched`): a leg starts at the rate its parent ended
at (`lr_scale_end`), walking past consolidation and skip-online steps, unless
`--lr-scale` is given — start a fresh chain explicitly (`--lr-scale 5` for a
material init).  The sidecar records `lr_scale` (start), `lr_scale_source`,
`lr_scale_end`, `lr_sched_cuts` and `lr_sched_r2` ([games, R², rate] per window);
the learner's state is `<tag>_work/lrsched.json`.  `--outcome-r2` logs the R²
windows without scheduling.  The learner's `--lr-scale` ceiling is 16 (was 4).

---

### LR Warmup

A linear warmup ramps the learning rate from 0 to its full value over the first
`TDLEAF_ADAM_WARMUP` Adam steps (default 100). The effective LR at step `t` is:

```
lr_effective = min(1.0, t / WARMUP) × lr_decay(LR0, cnt)
```

#### Motivation

Adam's bias correction handles cold-start `m` and `v` mathematically, but in practice
the first few steps can produce disproportionately large effective step sizes because
`v` hasn't accumulated a reliable variance estimate. For rarely-visited feature rows
that may not receive gradient for hundreds of games, the first update can overshoot.
Warmup smooths this transition at essentially zero implementation cost.

Set `TDLEAF_ADAM_WARMUP = 0` to disable warmup.

---

### Weight Persistence — `.tdleaf.bin` (version 12)

Saved at `{exec_path}<network>.tdleaf.bin`. The writer always emits v12; the loader
accepts v2–v12, reading and discarding any dropped legacy sections to stay aligned
before upgrading the file to v12 on next save. Current (v12) format:

```
[magic(4) + version(12)]
[v10+: nnue_content_hash(4)  — FNV-1a over source .nnue FT weight bytes]
[8 FC stacks: per-layer float32×128 weights/biases + uint32 counts]
[n_ft_rows(4 bytes)]
[per dirty row: fi(4) + ft_w[1024]×128 as float32[1024] + ft_cnt[1024] as uint32[1024]
                      + psqt_w[8]×128 as float32[8]    + psqt_cnt[8]  as uint32[8]]
[FT bias section (v4+): ft_bias[1024]×128 as float32[1024] + ft_bias_cnt[1024] as uint32[1024]]
[Adam v section (v6+):
  t_adam as uint32
  8 FC stacks × { v_l0_b, v_l0_w, v_l1_b, v_l1_w, v_l2_b, v_l2_w } as raw float32
  v_ft_bias[1024] as float32
  n_psqt_v_rows as uint32
  per dirty row: fi(4) + v_psqt[8] as float32[8]
]
[Adam m section (v7+):
  8 FC stacks × { m_l0_b, m_l0_w, m_l1_b, m_l1_w, m_l2_b, m_l2_w } as raw float32
  m_ft_bias[1024] as float32
  n_psqt_m_rows as uint32
  per dirty row: fi(4) + m_psqt[8] as float32[8]
]
[Sparse FT v section (v8+):
  n_ft_v_rows as uint32
  per row with non-zero v: fi(4) + v_ft[1024] as float32[1024]
]
```

**v12 dropped four sections that earlier versions carried** — all belonged to the
retired dense-piece-value channel and its gauge-anchoring machinery (see
`docs/history/TRAINING_HISTORY.md`): the piece-value weight section (v5+), piece-value
Adam v (v6+) and m (v7+) inside their respective sections, and the v11 PSQT
init-slot-means block. Loading a pre-v12 file reads and discards these bytes rather
than skipping the version outright, so old files upgrade transparently on next save.

Weight values are stored at 128× resolution (divide by 128 on load) to preserve
sub-integer drift across sessions. Adam v and m arrays are stored as raw float32 (no scaling).
Update counts drive Adam bias correction and persist alongside the weights.

The Adam v section persists gradient scale across sessions so Adam doesn't cold-start
with v=0. The Adam m section persists gradient direction so the optimizer continues in
the learned direction from the previous session — eliminating the slow/negative Elo
trend at the start of each new training run. FT weight v/m (~92 MB each) are NOT
persisted — too large, and FT weights use RMSProp (no m array).

Versions 2–11 are accepted on load with appropriate defaults; a notice is printed for
any version upgrade.

#### Source-.nnue content hash (v10+)

The v10 header stores an FNV-1a fingerprint of the source `.nnue` FT weight bytes,
computed once at load/init time (see `nnue_update_content_hash()` in `nnue.cpp`).
On load, if the stored hash does not match the hash of the currently-loaded `.nnue`,
the file is refused — preventing accidental pairing of trained weights with the wrong
baseline network. (Legacy multi-writer builds also re-checked the hash during the
save-time merge-read; with the merge gone, this load-time check is the guard.)

V5–V9 files have no hash and are accepted without a check; saving promotes them to
v10 carrying the current `.nnue`'s content hash. `--init-nnue` fingerprints the
freshly-initialised FT weights so the companion `.tdleaf.bin` is born consistent.
`scripts/train.py` also uses this hash as a pairing pre-flight before promoting a
`.tdleaf.bin` to the live training state — see
[The Hybrid Loop Workflow](#the-hybrid-loop-workflow--scriptstrainpy) below.

---

### Weight Persistence — Single-Writer Atomic Write

The actor/learner learner is the sole writer of `.tdleaf.bin`, so saving is a direct
atomic write: the file (magic, version, source-`.nnue` hash, then the in-memory FC/FT/PSQT
weights ×128, per-weight update counts, and Adam v/m as raw float32) is written to
`.tdleaf.bin.tmp` and `rename()`d over the target (atomic on POSIX) — no re-read, no
delta-merge. A `flock` on a companion `.tdleaf.bin.lock` is kept only as a cheap guard
against an accidental second concurrent writer; if it is somehow busy the checkpoint is
skipped and the full in-memory state is written on the next save (nothing is lost). The
save uses section-level buffered I/O with 4 MB stream buffers; measured learning overhead
vs. a no-learning control is ~+13% wall clock at depth 6, ~10% at depth 8.

The stored update counts drive Adam bias correction (`bc1`/`bc2`) and survive across
sessions with the weights they parallel.

**History.** Leaf once supported many engine instances writing one `.tdleaf.bin`
concurrently — the `match.py` pair and `--selfplay-gen` generation paths — via POSIX
locking and a read-modify-write *delta-merge*: each writer tracked only its own weight
deltas and, on save, re-read the file and applied `file + delta` (weights), additive
count merge, `max(v_file, v_local)`, and `(m_file + m_local)/2` per element. Those
generation modes and the entire delta-merge machinery were removed in the Phase-3
simplification once the single actor/learner learner became the sole optimizer; see
`docs/history/SIMPLIFICATION_PLAN.md`.

---

### Initialization

**Default (fine-tuning):** When no `<network>.tdleaf.bin` is found, the default network
for that executable, `<network>.nnue`, is used as a starting point and training proceeds
as gradient updates from that starting point. If `<network>.tdleaf.bin` is present, corresponding
to previous training, these values are loaded as updates to the default at startup. Any
additional training will further update the `<network>.tdleaf.bin` file.

**Training from scratch:** Use `--init-nnue --write-nnue <file>` to create a randomly
initialised `.nnue` with no source file required:

```sh
perl comp.pl init_nnue NNUE=1 TDLEAF=1
./Leaf_vinit_nnue --init-nnue --write-nnue nn-fresh.nnue
```

Three priors are available — matching `train.py`'s `--init-nnue [material|classical|noprior]`
choices (engine flags `--init-nnue`, `--init-nnue-classical`, and `--init-nnue-noprior`
respectively; see [The Hybrid Loop Workflow](#the-hybrid-loop-workflow--scriptstrainpy)):
plain classical material values, classical material with phase-interpolated
piece-square tables baked in, or a uniform 100 cp PSQT with no material or positional
prior at all.

A variant `--init-nnue-noprior` initialises **all** piece PSQT slots at 100 cp (symmetric
own=+V, enemy=−V; P=N=B=R=Q=100 cp) instead of classical material values — materially
blind from move 1, with N/B/R/Q differentiating from that 100 cp baseline via PSQT
updates during training, while `value[PAWN]` stays anchored at 100 cp throughout
(preserves SEE / material-accounting semantics). `scripts/train.py` exposes all of
these priors via `--init-nnue [material|classical|noprior]` when initialising a new
network.

This calls `nnue_alloc_arrays()` + `nnue_init_fp32_weights()` + `nnue_init_zero_weights()`:

| Component | Distribution | Notes |
|-----------|-------------|-------|
| FT weights (int16) | N(0, 44) | Zero mean; acc std ≈ √30 × 44 ≈ 241; ~40% CReLU active |
| FC0 weights (int8) | N(0, 4) | FC0 CReLU ≈ 3.8; keeps FC1→FC2 chain active |
| FC1 weights (int8) | N(0, 3) | Moderate — fan-in 30, low saturation risk |
| FC2 weights (int8) | N(0, 2) | Small — keeps initial positional output ≈ 0 cp |
| All biases | **0** (zero) | FT and FC biases zero-initialised |
| PSQT | Pure material (no PSQ bonuses) | Same value across all 8 buckets |

All int8 weight sampling uses **rejection sampling** (not clipping): values outside ±127 are
discarded and redrawn to avoid density spikes at the int8 boundary.

**Design philosophy: start quiet, let TDLeaf build structure from signal.** Initial NNUE
positional output should be near zero so that classical material dominates early play
(reasonable game quality from game 1). The network gradually grows its influence as
TDLeaf learns real patterns from self-play. Zero means (He/Kaiming principle) are the
correct starting point — non-zero means from a trained network are endpoints, not priors.

**FT weights (σ=44):** ~30 features active per position, so accumulator std ≈ √30 × 44 ≈ 241.
CReLU divides by 64 (>>6 shift), so the accumulator needs values in [0, ~8128] for non-zero
output. Acc std ≈ 241 gives ~40% non-zero CReLU activations with mean ~3 — rich, varied
input for FC0 learning from game 1. Too-small σ (e.g. 5) kills >99% of activations,
causing FT bias drift and mode collapse.

**FC0 weights (σ=4):** each CReLU layer divides by 64 (>>6 shift), so FC0 raw output must
be large enough that FC0_CReLU = FC0_raw/64 gives useful FC1 inputs. With σ=4 and ~400
active CReLU inputs of mean ~3: FC0 raw std ≈ 240, CReLU ≈ 3.8 — healthy FC1 input.
The passthrough (fwdOut) std ≈ 283 internal units ≈ 5 cp — still quiet.

**PSQT initialisation:** all 8 buckets receive identical pure material values from score.h
(P=5776, N=21776, B=23046, R=34425, Q=69144 internal units; scale = cp × 5776/100).
No piece-square bonuses are included — TDLeaf learns positional adjustments on top of
the material prior. Own pieces contribute positively; opponent pieces negatively.

Biases are zero-initialised because random N(μ,σ) from an unrelated SF15.1 distribution
adds noise TDLeaf must overcome via its near-cancelling per-game gradient structure.
FT weights already break symmetry across dimensions, so zero FT biases yield varied
SqrCReLU activations from game 1.

---

### Corpus Dumping (TDLEAF_DUMP_TSV)

Any TDLEAF build can emit offline-training corpora as a by-product of play — the
raw material for the offline consolidation mode documented in
[Offline Consolidation — Batch Training](#offline-consolidation--batch-training) below.
When the env var `TDLEAF_DUMP_TSV=<prefix>` is set, each engine process writes two
files at game end (append mode, per-process, format
`fen \t cp \t result \t ply \t depth \t gid \t endply`, cp/result white-POV;
`endply` = the game's final recorded ply, used by the batch trainer's
distance-decayed result weight):

| File | Position | `cp` label | `depth` column |
|------|----------|-----------|----------------|
| `<prefix>.<pid>.root.tsv` | played root of each recorded ply | root **search** score (search-amplified) | achieved ID depth |
| `<prefix>.<pid>.leaf.tsv` | PV leaf of each recorded ply | leaf **static** eval (self-distillation — the outcome label carries the signal) | 0 |

Filters: **root rows are ungated** (since 2026-09-28) — every recorded root is
written, and the quiet re-cut (`--bt-quiet-cp` on |cp − `gate`|) and the |cp| ≤
1500 cap are applied at corpus assembly (`train.py`, `sample_corpus.py`).  Root
rows also carry a 9th `pv` column (below).  Leaf rows keep the leaf-match gate,
|static − search| ≤ `TDLEAF_DUMP_QUIET_CP` (default 1000) and |cp| ≤
`TDLEAF_DUMP_MAX_CP` (default 1500). Only games that feed the TD update are
dumped, with the same outcome labels. The batch trainer gives `depth == 0`
records their own outcome-weight ceiling (`--bt-leaf-lambda`, default = the root
λ), so root and leaf corpora mix freely in one run.

When dumping is enabled, `tdleaf_record_ply` additionally snapshots the root
position and computes its static eval (one extra `nnue_evaluate` per recorded
ply; skipped entirely when the env var is unset).

**Generate-only play (`TDLEAF_FREEZE=1`, env):** freezes the weights at
runtime — games are recorded and dumped exactly as in a learning run, but
gradient accumulation, weight application, and all `.tdleaf.bin` writes are
skipped, so the corpus labels come from a fixed net.  This is the tool for
**controls that isolate label quality**, and it is what the actor processes of the
actor/learner split run.  It is *not* a production generation mode: freeze-generate
→ consolidate is closed at both d6 and d8 (see
[Current settled recipe](#current-settled-recipe) below and
`history/Online_Learning_Investigation.md` Parts 4 and 6).  If ever used for production
generation anyway, corpus dedup is mandatory — see the determinism caveat below.  Do **not** use the compile-time
`TDLEAF_READONLY=1` flag for this: it compiles out the record/update hooks
entirely, so a READONLY binary plays with frozen weights but **dumps no
corpus** (it exists for rating/inference binaries that load a `.tdleaf.bin`
pair).  Note the name: `TDLEAF_READONLY` is *only* a compile flag — exporting
it as an env var does nothing.

Frozen-pair determinism caveat: two identical frozen engines replay the exact
same game from each opening every time it comes up (including a color-swapped
repeat — the swap changes nothing when both sides are the same net), so the
unique-game count is capped at the opening-book size.  `train.py` guards
this automatically: generation always runs `--no-repeat`, it warns when
`--games` exceeds the book line count, and corpus assembly always drops
duplicate rows (which would otherwise straddle the trainer's by-game
train/val split and leak validation).  Still cap `--games` at the book size —
recycled openings are wasted generation compute even though dedup protects
the corpus.

---

### Outcome-Imbalance Drift — Guidance

Sustained training at a score far from 50% — e.g. vs. a fixed stronger opponent — can
collapse the net: the state-independent component of the TD outcome term is absorbed by
whatever channel can represent a constant (FC output biases first, then other
constant-capable channels), and positive feedback (pessimistic eval → worse play → more
losses) makes the drift monotone. Self-play is immune (wins/losses balance by
construction) and balanced play actively reverses accumulated drift. Diagnosed in
detail — including the incident that surfaced it and the mechanism analysis — in
`docs/history/TRAINING_HISTORY.md`.

**Guidance:**
- Keep the aggregate training score near 50%.  The default actor/learner path is
  self-play, so the score is balanced by construction; when mixing in a fixed
  opponent instead, a ~75/25 self-play/classic diet is stable without mirror
  segments.
- Fixed-opponent games harvest one learner trajectory per game vs. self-play's
  two — their value is diversity, not volume.
- Monitor the drift canaries between checkpoints with
  `scripts/diff_tdleaf_checkpoints.py`: per-stack fc2_bias, stack-0
  fc2_w[13]/[27], FC0 passthrough-row mean. Bias drift is visible within ~100k
  games, long before Elo shows it.
- A principled structural fix (outcome-baseline subtraction,
  `e'[t] = e[t] − EMA(engine-POV mean e)`, a no-op in balanced regimes) is
  designed but not implemented; adopt it if imbalanced-opponent training becomes
  a first-class mode.

---

### Horizon Noise Mitigation

#### Problem

TDLeaf uses consecutive leaf scores to form TD errors. When the score changes
dramatically from one ply to the next (e.g., 300+ cp), it is often because the
*next* position falls into a tactical sequence that lies beyond the current search
horizon — a tactic the current position's evaluator cannot see. Treating that
large score jump as a genuine evaluation signal distorts the gradient: the network
is penalised for correctly evaluating a position it cannot see past.

#### Approach 1 — Score-change clipping (TDLEAF_SCORE_CLIP_PAWNS)

The threshold is computed dynamically as
`score_clip_cp = TDLEAF_SCORE_CLIP_PAWNS × max(value[PAWN], 100 cp)`
(default `TDLEAF_SCORE_CLIP_PAWNS = 1.0`, i.e. 100 cp at the classical pawn value).
Under the current pure-PSQT default, `value[PAWN]` is fixed at 100 cp by
`NNUE_FIXED_PIECE_VALUES` (search keeps the classical value regardless of training), so
the threshold is effectively a constant `1.0 × 100 = 100 cp`. The `max(..., 100 cp)`
floor is retained as belt-and-braces against any future configuration that lets
`value[PAWN]` sag below the classical default; under `--init-nnue-noprior` the flat-100
cp PSQT init also keeps `value[PAWN]` anchored from move 1.
When the white-POV score change between consecutive moves exceeds `score_clip_cp`, the
`d[t+1] - d[t]` contribution to the eligibility trace is scaled down
*proportionally* so the effective change is capped at the threshold:

```
delta_d  = d[t+1] - d[t]
delta_cp = |score_white[t+1] - score_white[t]|
if delta_cp > score_clip_cp:
    delta_d *= score_clip_cp / delta_cp
e[t] = delta_d + λ * e[t+1]
```

This preserves the *direction* of the update while reducing its magnitude when the
score swing is large. Set `TDLEAF_SCORE_CLIP_PAWNS` to a very large value (e.g.,
1e4) to effectively disable this approach.

#### Approach 2 — Iterative-deepening stability weighting (TDLEAF_ID_VAR_SIGMA2)

The last `TD_ID_HIST = 4` iterative-deepening scores are tracked in
`tree_search::id_scores[]`. At each ply, their variance is stored in
`TDRecord::id_score_variance` (units: cp²). During the update, the gradient scale
is multiplied by a soft weight:

```
id_weight = 1 / (1 + id_score_variance / TDLEAF_ID_VAR_SIGMA2)
grad_scale *= id_weight
```

Positions with stable ID scores (low variance) receive full weight; positions whose
score fluctuated across search depths are down-weighted. `TDLEAF_ID_VAR_SIGMA2`
(default 10000 cp², equivalent to a 100 cp std-dev reference) is the reference
variance — a position with variance equal to `TDLEAF_ID_VAR_SIGMA2` receives half
weight. Set `TDLEAF_ID_VAR_SIGMA2` to a very large value to disable this approach.

#### Tuning guidance

| Hyperparameter | Default | Effect of increasing | Effect of decreasing |
|----------------|---------|---------------------|---------------------|
| `TDLEAF_SCORE_CLIP_PAWNS` | 1.0 (with 100 cp floor on `value[PAWN]`) | Less clipping; more sensitive to large swings | More aggressive attenuation of large score changes |
| `TDLEAF_ID_VAR_SIGMA2` | 10000 cp² (100 cp std-dev reference) | More tolerant of unstable ID scores | Stronger down-weighting of ID-unstable positions |

Both approaches are active simultaneously by default at the values above — no open
ablation is tracked for them currently. To isolate their individual contributions,
disable one at a time (set its constant to a very large value) and compare Elo over
~500 games against the baseline.

---

### PV quality — the leaf TDLeaf actually trains on

TDLeaf differentiates the **static eval at the PV leaf**, using the leaf as a
stand-in for the root's minimax value.  That only works if the recorded PV
actually locates the position the search valued, and by default it often did not.
Three mechanisms address it; all are **gated to TDLeaf learning play** and are
inert in competitive search (verified node-identical), so a plain `NNUE=1` rating
binary is unaffected and a TDLEAF binary can be rated with `--no-pv-learning`.

| flag (`define.h` / `tdleaf.h`) | default | what it does |
|---|---|---|
| `PV_LAST_RESOLVED` | **0** | When an aspiration iteration ends **unresolved**, hand back the PV, score and depth of the last iteration that DID resolve, instead of the root fail-high stub.  Default 0 since 2026-09-21: it hands back a shallower iteration's MOVE and cost 282.6 ± 12.1 Elo.  Moot since 2026-09-27 — `PV_WIDEN_UNRESOLVED` leaves no unresolved iteration to substitute for |
| `PV_WIDEN_UNRESOLVED` | 1 | Learning play only: when the aspiration loop would exit with the iteration unresolved (the sequential fail-high/fail-low break), widen to `(-MATE,+MATE)` ONCE and re-search.  Takes stubs to 0 and resolution to 100% at −6.08 ± 10.74 Elo.  Replaced the `PV_NO_ALPHA_RAISE`/`PV_NO_BETA_LOWER` stopgap, deleted 2026-09-27.  ⚠️ Widening EVERY iteration instead costs −444.74 ± 26.25 Elo (`Learning_Investigation.md` §1 R) |
| `PV_NO_TT_CUTOFF` | 1 | Suppress TT **cutoffs** at PV nodes (all three probe sites, main search and qsearch).  TT stores, move hints and ordering are untouched |
| `TDLEAF_LEAF_MATCH_CP` | 10 | A record contributes a gradient — and its leaf row is dumped — only when `\|leaf_static − propagated root search\| ≤ 10 cp` |

**The fail-high stub.**  The root move handler does not call `pc_update` on a
fail-high; it writes `pc[0] = {move, TT-guessed reply, NOMOVE}` explicitly.  That
2-ply stub reaches the caller whenever the iteration never resolves — sequential
fail-high/fail-low, or a node-budget interrupt — and was 35.9% of searches.  The
second move was never searched and the score is a bound.

**What the PV still is.**  Even repaired, the triangular-array PV is an
*approximation*: the leaf position and its accumulator are provably exact
(`TDLEAF_CHECK_ACC` reports zero mismatches), but the root score is not that
leaf's static eval in roughly half of records, because a real alpha-beta search
can take its value from a node the stored PV does not name.  Six candidate causes
were tested and excluded (aspiration clamping, the score hash, leaf quiescence,
an off-by-one, the accumulator rebuild, fail-hard clamping).  The residual is
**symmetric** — leaf higher 27.4% / lower 27.4%, mean +0.7 cp against sd 74 — so
it is variance, not bias.  `TDLEAF_LEAF_MATCH_CP` filters it rather than training
on it.

**Why one constant works.**  Across the `m260720` chain from 1e5 to 7e6 games the
exact-match spike grows (38% → 55%) but the error *scale* does not: sd flat at
63–72 cp, the `≤10 cp` band flat at 78–82%.  The gate needs no maturity schedule.
Retention: 10 cp ≈ 74% of records, 25 cp ≈ 85%, 0 disables.  Mates and
draw-scored lines are excluded for free — their value comes from a terminal rule,
not from evaluating the leaf.

**Combined effect on label quality** (150 games, d8/4000n): coherent bias
**−24.88 → +0.15 cp**, sd **185.9 → 79.7**, records reaching full depth
**42% → 86%**.  Cost: 0.18 ply of search depth and ~1% wall clock from the TT
half, and ~26% fewer recorded plies.  **No Elo measurement yet** — four prior
interventions in this investigation were correct at the label level and bought
nothing, so treat this as unproven until a leg is rated.

⚠️ **Learner-side trap.**  `TDRecord::leaf_ok` is **not** a `.tdg` field and the
learner never calls `tdleaf_record_ply` — it is recomputed in
`tdleaf_rebuild_record`.  Any future TDRecord field that the learner needs must
be recomputed there or added to the trajectory format, and must be smoke-tested
through the **actor/learner** path (`--traj-out` then `--learn-stream <dir>
--refresh-scores`), not just single-process `--selfplay`.  Getting this wrong
silently produced an empty leaf corpus *and* zero applied gradients.

---

## Offline Consolidation — Batch Training

Offline consolidation is supervised training on quiet-position corpora harvested from
already-played games (self-play or PGN import), running many shuffled epochs of full
gradient descent over every layer — extracting more from existing games than online
TDLeaf's single, in-order pass can. It reuses almost all of the online machinery (same
forward pass, same per-position update math, same Adam optimizer and pure-PSQT material
representation) but drives it from a static corpus instead of live play.

### Corpus Format

Tab-separated text, one quiet position per row (produced by both corpus sources
below; `#` comment lines and a `fen`-prefixed header are skipped by consumers):

```
fen  cp  result  ply  depth  gid  [endply]
```

| Column | Meaning |
|---|---|
| `fen` | Shredder-FEN of the position (castling/ep unused by the trainer) |
| `cp` | eval label, **white POV**, centipawns |
| `result` | game outcome, **white POV**: `1` / `0.5` / `0` |
| `ply` | 1-based ply index within the game |
| `depth` | search depth of the eval label; **0 = no search label** (see below) |
| `gid` | stable game id — the trainer splits train/validation **by game** |
| `endply` | *(optional)* the game's true final ply — exact distance base for the result decay. When absent, the trainer falls back to the per-`gid` max ply seen in the corpus (short by the quiet-filtered game tail, a mild ~uniform over-weighting of the result). Both corpus producers write it since 2026-07-04. |
| `gate` | *(optional, in-engine dumps since 2026-09-03)* the value the dump-time quietness test compared `cp` against, in the **same POV as `cp`** — root static for root rows, the propagated root search score for leaf rows. The dump gate was exactly `|cp − gate| ≤ TDLEAF_DUMP_QUIET_CP`, so **the gate is re-cuttable offline** with `--bt-quiet-cp` (see below). Consumers that know only 7 columns ignore it. |
| `pv` | *(root rows only, since 2026-09-28)* the PV the actor walked from this root to its leaf, space-separated tokens `<from><to>[promo][x<captured>][+][c][e]` — e.g. `e4d5xp+`.  Squares are Leaf's internal from/to, so a castle is the **king's** move to its destination (from == to is possible in Chess960), marked `c`; `e` = en passant; promotion and captured pieces are lowercase letters.  `-` = empty PV; a trailing `...` = longer than 64 moves.  The flags are computed on the actor from the real game state, so no consumer needs to replay the moves (the FEN has no castling rights).  Carried actor → learner in `.tdg` v3.  The trainer ignores it, and `train.py` strips it from the assembled `corpus.tsv`. |
| `leaf_ok` | *(root rows only, since 2026-10-02)* `1` if the PV's leaf static reproduces the root score propagated to it within `TDLEAF_LEAF_MATCH_CP` (10 cp) — the PV is the line the score came from; the same test that gates the leaf row and the online trace.  ~3% of rows read `0`, mostly short draw lines in endgames.  `train.py --bt-quiet-pv` requires `1` when the column is present.  Stripped from `corpus.tsv` like `pv`. |

**Ply units:** both corpus producers write true **game plies** (every half-move)
in the `ply`/`endply` columns (game-ply λ^Δ era, since 2026-07-07) — the
in-engine dump's `ply` is the engine's own game-ply counter at record time, not
a per-record index, so it lines up exactly with PGN extraction's half-move
counting. The online trace uses the same convention: `dply` in
`tdleaf_update_after_game` is the true game-ply gap between consecutive records
(2 in the two-process harness, since each engine only records its own moves; 1
under internal self-play). `TDLEAF_LAMBDA` (0.985) is therefore a single
per-game-ply constant valid unchanged as `--bt-td-lambda` for either corpus
type — no conversion needed, and no reason to mix the two sources differently
in one decayed training run. (The K/λ calibration pipeline —
`extract_positions.py` / `analyze_calibration.py` — also fits λ directly per
*game ply* from PGNs, which is why its fitted band is directly comparable to
`TDLEAF_LAMBDA` without a conversion.)

**The depth-0 rule:** records with `depth == 0` (leaf-dump rows, whose `cp` is the
net's *own static eval* at dump time, acting as a magnitude anchor) get their own
outcome weight, `--bt-leaf-lambda` — **default: the same λ as roots** (the
recommended setting). Set `--bt-leaf-lambda 1.0` for the old outcome-only behaviour, or
any other value to sweep the leaf blend independently of the root blend. Records with
`depth > 0` carry a search-amplified label and always use `--bt-lambda`. This lets root
and leaf corpora mix freely in one training run.

### Building Corpora

#### 1. From PGNs — `scripts/extract_quiet_positions.py`

Replays existing games (python-chess, Chess960-aware, multiprocessed ~2,300
games/s) and emits root positions with their search-score labels from the move
comments. Quiet filters: in-check, played-move-is-capture/promotion/check,
missing/mate eval, |eval| cap, min-ply, fifty-move clock; duplicate control via
Zobrist hash with a per-position record cap (FRC openings repeat massively).
See `SCRIPT_USE.md` for the option table.

#### 2. During play — `TDLEAF_DUMP_TSV` (in-engine)

Any TDLEAF build dumps corpora as a by-product of online play — PGN retention
becomes optional:

```sh
TDLEAF_DUMP_TSV=iter2 python3 match.py Leaf_vtrain_a Leaf_vtrain_b ...
```

writes two per-process files at game end:

- `iter2.<pid>.root.tsv` — played root positions, **search-score labels**
  (white POV), `depth` = achieved ID depth.  **Every** recorded root, ungated
  (since 2026-09-28); the quietness choice is made at assembly — PV quietness
  (`--bt-quiet-pv`, no tactic in the first two PV plies) by default since
  2026-09-29, the |root static − root search| ≤ `--bt-quiet-cp` gate for rows
  without a `pv` column.
- `iter2.<pid>.leaf.tsv` — PV-leaf positions, static labels, `depth` 0. Leaves
  are distribution-matched to what the net actually evaluates in search; their
  training signal is the outcome label.

`TDLEAF_DUMP_MAX_CP` (default 1500) caps |eval| for leaf rows; root rows are
capped at assembly instead. Results are labelled
via the engine's normal game-outcome path (protocol result or UCI
self-adjudication), so only games that feed the TD update are dumped.

### The Batch Trainer — `--batch-train`

Built into any `NNUE=1 TDLEAF=1` binary (`src/nnue_batch_train.cpp`). Loads the
base `.nnue` + `.tdleaf.bin` next to the binary exactly like a normal training
session, trains on the given TSVs, writes per-epoch snapshots, and exits:

```sh
./Leaf_vbt --batch-train corpus_a.tsv,corpus_b.tsv --bt-out myrun \
           [--bt-epochs 3] [--bt-lambda 0.7] [--bt-leaf-lambda <λ>] \
           [--bt-td-lambda 0.985] [--bt-K 220] [--bt-lr 1.0] \
           [--bt-batch 512] [--bt-val 0.05] [--bt-seed 42] [--bt-max 0] \
           [--bt-threads 8] [--bt-clip-every 64] [--bt-loss-gamma 1.0]
```

#### Relabelling a corpus on current weights — `--bt-rescore`

`--bt-rescore FILE` is a read-only pass that writes this net's evaluation of
every corpus row — white-POV centipawns, one per line, **in input order** — and
exits.  Because the output is line-aligned with the input it pastes straight
onto a parallel file, which is what it was built for: joining a corpus's root
rows to their PV leaves on `(gid, ply)` and replacing each root's stale search
score with the current net's evaluation of its leaf.

```sh
./Leaf_vbt --batch-train pairs_leaf.tsv --bt-rescore leaf_cp.txt --bt-threads 8
paste leaf_cp.txt pairs_root.tsv | awk -F'\t' 'BEGIN{OFS="\t"}
  { c=$1; $1=""; sub(/^\t/,""); $2=c; print }' > retargeted.tsv
```

Alignment is the whole contract, so it refuses `--bt-rows` and `--bt-quiet-cp`
(both drop rows at load) and asserts the loader kept every record.

> **Result of the experiment it was built for: null.**  Retargeting bought
> −2.5 ± 21.0 Elo, and refreshing the labels between epochs a further
> −6.0 ± 20.8.  The seed→generator correction moved labels 31.8 cp for zero
> gain; the epoch-to-epoch refresh moved them only 14.0 cp.  See
> `history/Online_Learning_Investigation.md` 7.7 — the mode is kept because it is
> general and cheap, not because that experiment worked.

#### Retargeting root labels — `train.py --bt-rescore`

`--bt-rescore` folds the whole retargeting pipeline into a normal run: for every
corpus source it merge-joins root rows to their PV leaf on `(gid, ply)`,
re-evaluates each leaf with `--bt-rescore` on the **seed state** (the weights
training is about to start from), and writes a root-row file whose `cp` column
is the leaf's fresh evaluation.  Assembly then proceeds unchanged.

```sh
python3 train.py --tag <tag> --continue <prev> --bt-rescore        # full retarget
python3 train.py --tag <tag> --continue <prev> --bt-rescore 0.5    # half-way blend
```

It runs **before** assembly deliberately: the retargeted file *is* the source, so
row counting, Bresenham quotas, dedup and gid renumbering are untouched, and the
row budget cannot silently under-deliver the way a post-assembly filter would.

Constraints, both enforced at argument-parse time so a bad invocation cannot
promote `--state` over the live state before failing:

- **`--bt-rows root` is required.**  Rewriting root labels while also training on
  leaf rows that kept their own labels is not a coherent objective.
- **Every source must carry leaf rows.**  Raw dumps do; a root-only archive does
  not, and the run dies naming the source rather than building a corpus where
  some labels are retargeted and some are not.

Pairing loss is small at the current wide dump gate — ~98–99% of root rows pair
— because the gates are what break pairing, not the data (root is gated on
`|root_static − root_search|`, leaf on `|leaf_static − propagated root search|`).
Cost is ~12 minutes on a 190M-row window: ~5 min to join, ~7 min to rescore.

> **Measured null on the mature `m260720` chain: −2.5 ± 21.0 Elo**, and
> refreshing the labels between epochs a further −6.0 ± 20.8
> (`history/Online_Learning_Investigation.md` 7.7).  The seed→generator correction moved
> labels 31.8 cp on average and bought nothing, because the bootstrap was
> saturated — there was no information in the correction the net did not already
> have.  It is worth retrying only *below* saturation, e.g. early in a fresh
> chain, where the static eval is still far from search.

#### Is there anything left to learn? — `--bt-diag`

`--bt-diag` turns the trainer into a read-only diagnostic: it loads the corpus and
the paired state exactly as a training run does, evaluates each row once, prints a
decomposition, and exits without touching a weight.

```sh
./Leaf_vbt --batch-train corpus.tsv --bt-diag --bt-threads 16
```

For every row it compares three predictors of the game outcome — `d` (the net's own
static eval as a probability), `p_lab` (the corpus `cp` label as a probability), and
the actual `result` — and reports `ΔMSE_out = MSE_out(net) − MSE_out(label)`.  The
bootstrap `E ← search(E)` has headroom only while the label predicts the outcome
**better** than the net does; `ΔMSE_out ≈ 0` means distilling those labels cannot
make the net a better outcome predictor and that channel is saturated.  Rows are
broken out by class (root / leaf), by ply-gap from game end, by piece count (NNUE
material stack), and by `|label − net|` in 10 cp bins.

Use it to decide whether a corpus is worth consolidating *before* spending an epoch
on it, and to compare corpora (or generation settings) against a fixed net.  See
`docs/history/Offline_Learning_Investigation.md` for the analysis this was built for.

> **⚠️ `ΔMSE_out` prices label *information*, not label *usability*.**  It is an
> upper bound on the signal a corpus can offer, not a training recommendation.
> The clearest case: rows with `|cp − gate| > 140` carry labels **52% better than
> the net** at predicting game outcomes (corr +0.73), and training on them costs
> **28 Elo** — their labels are good precisely because *search resolved a tactic*,
> which is exactly what a static evaluator cannot represent
> (`history/Offline_Learning_Investigation.md` Part 4).  High `ΔMSE_out` means "worth
> investigating", never "worth training on".  Rate by gauntlet.

#### Re-cutting the quiet gate offline — `--bt-quiet-cp`

The dump-time quietness gate (`TDLEAF_DUMP_QUIET_CP`, default 60 cp) used to be an
**irreversible** decision: rows it rejected were never written, so the only way to
ask "was the gate too tight?" was to regenerate — and two generation runs from the
same seed diverge, confounding the gate with different games.

Since 2026-09-03 both dump files carry a `gate` column recording what the test
compared `cp` against, so the condition `|cp − gate| ≤ QUIET_CP` can be re-applied
at training time:

```sh
# generate once with the gate wide open ...
TDLEAF_DUMP_QUIET_CP=1000 python3 selfplay_run.py ...

# ... then any narrower gate is a filter over the SAME rows, perfectly paired
./Leaf_vbt --batch-train corpus.tsv --bt-quiet-cp 60    # reproduces the old default
./Leaf_vbt --batch-train corpus.tsv --bt-quiet-cp 200
./Leaf_vbt --batch-train corpus.tsv                     # no gate at all
```

`--bt-quiet-cp 0` (the default) keeps whatever the dump applied.  Rows with no
`gate` column are always kept — their gate is unknowable, and legacy corpora were
already cut at dump time.  `--bt-diag` bins by `|cp − gate|` when the column is
present, so the value of each gate width can be read off **before** training
anything.

**The gate is therefore now a training-time hyperparameter, and generation dumps
wide by default** (`TDLEAF_DUMP_QUIET_CP = 1000`, recovering 1.76× the root rows
and 1.39× the leaf rows the 60 cp gate admitted).  It costs the online phase
nothing — the gate is consulted in the dump path only, never in the TD update.

**On the gate width itself: 60 cp is right, and widening it does not help.**  A
row-matched four-arm test (gate 60 / 120 / 200 / none over the same 100k games)
found 60–200 flat and *no gate at all* **28 Elo worse** against the foreign anchor.
The tail the gate discards carries the information but not usable signal — those
labels are good because search resolved a tactic a static eval cannot represent.
See `docs/history/Offline_Learning_Investigation.md` Part 4.  Dumping wide is still correct:
it costs nothing, and it makes the width a knob rather than a baked-in decision.

The knob is **`train.py --bt-quiet-cp` (default 60)**, and it acts at corpus
*assembly*, not at training: the budget and the per-source quotas count only rows
that survive the gate, so the re-cut shrinks the corpus instead of silently
delivering a fraction of the requested training set — the same failure mode
`--bt-rows root` had.  Only ~57% of a wide dump's root rows fall inside 60 cp, so
this matters: assembling a wide corpus without the re-cut reproduces the `gnone`
arm and costs ~28 Elo.  Corpora dumped before 2026-09-03 have no `gate` column
and pass through untouched — they were already gated at dump time, so a window
that mixes old and new corpora is gated consistently at 60 either way.

#### Whole-history consolidation — `train.py --consolidate N` (since 2026-10-08)

An offline-only chain step: no new games.  The last N legs of the `--continue`
chain (raw dumps, the `--continue` leg included) are paired root-to-leaf, every
root label is re-scored to its PV leaf's static on the STARTING net (the
`--continue` leg's final), and ALL training rows are consolidated:

```sh
python3 train.py --tag m260929-7.5e6g-cons6 --continue m260929-7.5e6g --consolidate 6 \
    --epochs 2 --gauntlet-epochs --gauntlet-tdleaf --gauntlet-depth 8 ... (usual rating flags)
```

`--consolidate N` is shorthand for `--skip-online --corpus-window N --bt-rescore 1.0
--corpus-weight game --corpus-rows all --bt-rows root`.  Root rows are pre-filtered
on the label-independent part of the training rule (PV-quiet, `leaf_ok`) before
pairing, the legs are re-labelled in parallel (`--retarget-jobs`, default 8), and
the |cp| ≤ 1500 cap applies to the NEW label at assembly.  The sidecar records
`gen_mode: consolidation`, so `leg_summary.py` shows it as a chain step (sorted after
its parent) and the next leg continues from it as usual.  Memory: the assembly
dedup is 8 B/row (bounded), the trainer 40 B/row — ~18 GB at 380M rows; use
`--assemble-only` and run the printed trainer command separately if both would not
fit.  Measured first by hand (`Learning_Investigation.md` §1 W): 10 legs, 382.5M
rows, two epochs → +60 at depth 8 and +42 at 3+0.05 over the starting net.

#### PV quietness — `train.py --bt-quiet-pv` (the default since 2026-09-29)

The residual gate conditions on the label's own error: it keeps positions where
the net already agrees with the search.  Root rows dumped since 2026-09-28 carry
their PV, so `train.py` now selects them by **what happens at the board**
instead: a root row trains iff its PV has **no capture, check or promotion in the
first K plies** (`--bt-quiet-pv K`, default 2 = the root move and the reply), with
**no residual gate**.  `--bt-quiet-pv-cap CP` adds a residual cap on top (off by
default); `--bt-quiet-pv 0` restores the 60 cp gate for every row.  Rows with no
`pv` column (older dumps, leaf rows) always use `--bt-quiet-cp`, so a window that
mixes old and new corpora stays well defined.  Root rows that also carry
`leaf_ok` (dumped since 2026-10-02) must have it set: the PV being judged has to
be the line the score came from.  On 3e6g the ~3% of P1 rows that fail it were
short draw lines (two-thirds have PVs of ≤5 moves, 88% from drawn games), which
the PV test passes by default; dropping them was Elo-neutral (−0.7 ± 5 at depth 8,
8000 games), so the requirement is for correctness.  The budget and quotas count rows
passing the filter, exactly as for the gate (one shared `row_quiet()`), and each
filter keeps its own row-count cache (`<dump>.rows.g60.pv2`, …).

Measured on `m260921-4.5e6g` (same post-online state, games, 34.9M-row budget and
seed; depth 8, 8000 games vs `classic_eval`, ±3.5): 60 cp gate **+8.3**, PV-quiet
k=2 **+33.2**, PV-quiet + 200 cp cap +31.6.  The gain is the quiet rows the gate
rejected; removing the gate's loud rows alone is neutral.  See
`docs/Learning_Investigation.md` §1 V.

> **Current defaults:** `--bt-K 220` cp with the default pure λ-return target —
> `--bt-lambda` and `--bt-leaf-lambda` default to `1.0` and stay dormant scale knobs;
> `--bt-td-lambda` (default `TDLEAF_LAMBDA` = 0.985) is the single knob of record for
> outcome-weight decay. When calibrating `--bt-td-lambda` on a **new** corpus, don't
> reuse a value blindly — check the trainer's printed mean decay and aim for a mean
> outcome mass ≈ 0.25–0.33 (see
> [Recalibrating K/λ](#recalibrating-kλ-reproducing-the-analysis) below).

Design principles:

- **Maximum reuse of the online machinery.** The per-position update goes through
  `nnue_init_accumulator` → `nnue_forward_fp32` → `nnue_accumulate_gradients` →
  gradient clipping / per-section Adam / requantize. The gradient-scale formula
  mirrors `tdleaf_accumulate_game`, so the online LR calibration carries over
  unchanged.
- **Target:** `p = w·result + (1−w)·sigmoid(cp/K)` with the distance-decayed
  result weight `w = λ_eff · td_λ^(N−ply)` — the outcome's credibility decays
  with distance from the game end, exactly as the terminal outcome's weight
  decays in the TD(λ) forward-view λ-return, and the freed weight returns to
  the eval bootstrap so the two weights always sum to 1 (targets stay
  calibrated at any decay). `λ_eff` is `--bt-lambda` for root rows and
  `--bt-leaf-lambda` for leaf rows; `N` is the game's final ply (`endply`
  column, or per-game corpus max as fallback); `--bt-td-lambda` defaults to
  `TDLEAF_LAMBDA` (0.985, `tdleaf.h`) so offline targets reconstruct the same
  λ-returns the online games were trained on, and `1.0` reproduces the flat
  blend `p = λ·result + (1−λ)·σ` bit-for-bit. Squared error in probability
  space (the same update form as the TD rule); all of λ/td_λ/K are
  training-time hyperparameters — never baked into the data. Because the decay
  compounds across many plies, a nominal ceiling λ delivers noticeably less than
  its full flat-blend outcome mass in practice — check the trainer's printed
  mean decay for a given corpus (see
  [Recalibrating K/λ](#recalibrating-kλ-reproducing-the-analysis)) rather than
  assuming the flat-blend equivalence holds unchanged under decay.
- **Loss shape** (`--bt-loss-gamma`, default 1.0): scales the per-position gradient by
  `(d·(1−d))^γ / K` — `γ=1.0` is standard MSE-on-probability (default), `γ=0.0` reduces
  to cross-entropy, `γ=0.5` is a focal-loss compromise between the two. A
  training-time hyperparameter, like λ/td_λ/K — never baked into the data.
- **Packed records** (occupancy bitboard + piece nibbles, ~40 B each): a 200M-
  position corpus fits in ~8 GB RAM.
- **Validation split by game** (hashed `gid`), reported per epoch — but rate
  snapshots by gauntlet, not by validation loss (validation MSE is a poor proxy for
  playing strength: it can oscillate while strength rises monotonically).
- Throughput ≈ 31k positions/s single-threaded (≈ 18 min/epoch per 34M
  positions); substantially higher with `--bt-threads 8` (see below).

#### Per-epoch snapshots and pairing rules

- `<prefix>_epN.nnue` — a fully self-contained snapshot (PSQT holds all trained
  material); use to compile rating binaries (plain `NNUE=1` build). Not a valid
  base for further training.
- `<prefix>_epN.tdleaf.bin` — pairs with the **original base `.nnue`** to resume
  or seed further training. The v10 content-hash check refuses a mispairing at
  load and save (loudly), so the two snapshot types cannot be confused silently.

The base `.nnue` never changes across iterations: every consolidated `.tdleaf.bin`
of every generation pairs with the original base.

### Threaded Training — `--bt-threads`

`--bt-threads N` parallelizes gradient computation **within each batch** in a
single process. A batch's positions are split contiguously across N worker
threads; every thread computes forward + backprop against the **same frozen
weights** into its own gradient buffer. The workers are then summed into the
global buffer in thread-index order (deterministic for a fixed thread count),
and a single Adam step + requantize runs on the merged gradient.

This is **synchronous data parallelism**: no optimizer step happens until every
thread's gradients for the batch are in, so it is *mathematically identical* to
single-threaded training — same weights seen by every gradient, same number and
sequence of Adam steps, same batch size, same LR calibration — up to
floating-point reduction order. `--bt-threads 1` reproduces the pre-threading
trainer **bit-for-bit** (verified by a git A/B: identical `.tdleaf.bin` and
`.nnue`). Measured **~2.85× on 8 performance cores** (30k → 86k pos/s on a 570k
corpus; a ~3–4 h gen-2 consolidation drops to ~1.3 h). Both the per-position
forward/backprop and the per-batch Adam step (FC stacks + FT rows) are
parallelized; a targeted requantize (only the rows the step touched) keeps the
serial tail cheap. The per-epoch log prints a phase-timing line (compute /
reduce / clear / serial-tail) to watch the remaining serial work.

The per-batch fixed costs (serial tail, gradient-buffer clear, the L2 clip-norm
scan) dominate wall clock at small batch sizes more than gradient compute itself.
Two knobs address this:

- **`--bt-clip-every N`** (default 64): the L2 clip-norm scan is serial and would
  otherwise touch every dirty FT/PSQT row each batch, but the clip essentially
  never fires on self-play corpora (batch norms run well under threshold in
  practice). The norm is computed on every Nth batch only; skipped batches still
  run the freeze-passthrough housekeeping. Safety: if a sampled norm ever exceeds
  half the threshold, per-batch scanning is restored for the rest of the run.
  `--bt-clip-every 1` recovers exhaustive per-batch scanning.
- **`--bt-batch`** (default 512): raising the batch size amortizes the fixed
  per-batch costs over more gradient compute, trading a small amount of final
  strength for throughput. **Keep `--bt-batch 512` for production consolidations
  (the promoted net); use `--bt-batch 2048` at the same `--bt-lr` for sweeps and
  probe arms** where turnaround matters more than the last few Elo. Do not scale
  `--bt-lr` up with batch size — Adam's normalized steps largely absorb the
  batch-size change already, and classical √/linear LR-scaling rules make
  larger-batch runs roll over early instead of converging further.

Multi-process sharded training (`--bt-sync`) was tried and removed in favor of
within-batch threading, which has no gradient staleness between synchronization
points; see `docs/history/TRAINING_HISTORY.md` for why sharding was abandoned.
(The multi-process delta-merge save protocol was also removed once the
actor/learner learner became the sole writer — see
[Weight Persistence](#weight-persistence--single-writer-atomic-write) above.)

---

## Generation Modes — Internal Self-Play and the Actor/Learner Split

The **actor/learner split is the only generation mode**: `N−1` frozen actors play
internal self-play and emit `.tdg` trajectories, and **one** learner consumes them
with a single optimizer — the sole `.tdleaf.bin` writer, so there is no multi-writer
merge in the training path.  `train.py` always generates this way (no mode flag).

The two former alternatives were removed once actor/learner became the settled
architecture: the `match.py`/fastchess **UCI engine pair** (2 engines/game, N
optimizers merged via the multi-writer `.tdleaf.bin` protocol; UCI self-adjudication
undersampled draws in the corpus by ~40%) and **`--selfplay-gen`** (N independent
striped `--selfplay` engines, also merged).  The engine's internal `--selfplay`
driver that both used lives on as the per-actor engine of the split.  `match.py`
itself remains — it is the gauntlet/rating tool, not a training generator.

### The engine's internal self-play driver (`--selfplay`)

`Leaf_vX --selfplay --epd FILE --games N --depth D [--epd-offset K --epd-stride S]
[--epd-shuffle SEED] [--traj-out DIR] [--no-adjudication] [--max-ply P] [--tdleaf-out PATH]
[--pgn-out FILE] [--pgn-name TAG]`

Plays whole games in-process: openings from plain 4-field EPD lines (FRC-ready),
`tdleaf_record_ply` after **every** search (records alternate root STM; the
`pow(λ, dply)` trace handles the 1-ply gap automatically), exact terminal
detection (mate/stalemate/50-move/3-rep/insufficient material/max-ply) plus
optional fastchess-style resign/draw adjudication.  Per-game reset mirrors
`ucinewgame` (full hash realloc — TT probes match on key only).  Deterministic:
a game is a pure function of (opening, depth, net) at 1 thread.  Learning env
is unchanged from harness play: `TDLEAF_FREEZE=1` + `TDLEAF_DUMP_TSV` = frozen
corpus generation; unfrozen = live online learning.

### The actor/learner split (`.tdg` trajectories + `--learn-stream`)

Actors run frozen with `--traj-out DIR`, writing one binary `.tdg` file per
learned game (write-then-rename; `src/selfplay_traj.h`): positions, search
outputs, and POV/gate metadata only — accumulators, features, and stack
indices are rebuilt by the learner (`tdleaf_rebuild_record`), which is **exact**
(integer accumulator rebuilds equal the incremental PV-walk snapshots; verify
any change with `TDLEAF_CHECK_ACC=1`).  The learner
(`--learn-stream DIR [--total-games N] [--refresh-scores] [--publish X.nnue]`)
consumes files oldest-first, validates magic/version/net-content-hash, and runs
the **exact online update** — with identical starting state and env it
reproduces a single-process online run's `.tdleaf.bin` byte-for-byte (the
Stage-1 bit-exactness gate; it caught the FRC castle accumulator bug).

`scripts/selfplay_run.py` drives the ensemble with epoch-style weight refresh:
the learner's state saves are atomic, and actors exit every `--games-per-actor`
games and respawn, reloading the latest state.

### Game records — the generation PGN (`--pgn-out`)

Actors write the games they play to PGN, one file per actor process.  This is
the **only complete record of a generation run**: the TSV corpus is quiet-gated
(`--quiet-cp`, and the `gate` column can only narrow it further), and the `.tdg`
stream is consumed and archived away.  Neither can reconstruct a game — `.tdg`
carries positions but no move order and no clock — so anything you later want to
ask of the games themselves (re-cutting the quiet gate, game-length or
decisiveness diagnostics, feeding `extract_positions.py`) needs the PGN.

```sh
Leaf_vX --selfplay ... --pgn-out games.pgn --pgn-name Leaf_vtrain_hl_a
```

The format is what fastchess wrote, so the existing readers
(`extract_positions.py`, `pgn_winrate.py`, `bayeselo_ratings.py`) take these
files unchanged:

```
[Result "0-1"]
[SetUp "1"]
[FEN "rnbqk2r/p1ppppbp/1p3np1/8/5PP1/1PN5/PBPPP2P/R2QKBNR b HAha - 0 1"]
[Variant "Chess960"]
[Termination "normal"]
[SearchBudget "depth>=6 then up to 800 nodes/move"]
[NetHash "6ed2d0e2"]

1... Bb7 {+0.99/6 0.002s} 2. Nf3 {-0.95/6 0.000s} Nxg4 {+0.96/6 0.001s} ...
```

Notes on the details that matter:

- **Castling is Shredder-FEN** (`HAha`), not the EPD's X-FEN `KQkq`, so the FRC
  openings survive a round trip through tools that don't implement X-FEN
  disambiguation.  `[Variant "Chess960"]` is stamped on every game — the book
  mixes FRC and standard openings and standard chess is a well-formed Chess960
  position, so one tag for the whole file keeps the reader's job simple.
- **The score is the moving side's POV** in pawns, the fastchess convention;
  it comes straight from `ts.g_last`, which is already root-STM POV.  Mate reads
  `+M5` / `-M5`.
- **The clock is `gettimeofday`, not `GetTime()`** — the latter is centiseconds
  and a move at depth 6 / 800 nodes costs single-digit milliseconds, so every
  time would have read `0.00s`.
- **Every game is written**, including the ones the learner never sees: an
  already-terminal opening, an early 3-rep below `TDLEAF_MIN_PLIES_REP`, and an
  aborted game (`Result "*"`, `Termination "abandoned"`).
- `[NetHash]` is the actor's base-net content hash, so a game can be tied to a
  weight vintage across the epoch respawns.

Cost: four paired 200-game runs measured **+0.23% of actor wall clock**, inside
the run-to-run spread — treat 0.5% as the bound.  (An earlier proxy using
`--verbose`, which writes unbuffered per move, read +0.77%; buffering and one
flush per game is what closes that gap.)  Size is 3.9 KB/game raw and 1.0 KB
gzip'd — **1.16 GB / 304 MB per 300k games**.  SAN generation touches only copies
of the position, so the games played are bit-identical with and without the flag:
verified over a fixed 150-game slice producing the same W/D/L, the same
termination histogram, and byte-identical FEN headers.

`scripts/selfplay_run.py --pgn-dir DIR` wires it per actor; `train.py` turns it
on by default and concatenates the per-actor files into
`<tag>_work/<tag>_gen.pgn.gz` at end of run (`--no-gen-pgn` to skip,
`--keep-work` to leave them uncompressed in `<tag>_work/pgn/`).

### Online-stability rules (hard-won; both cost a full iteration to learn)

1. **Play to natural termination.**  With learning in the loop, resign/draw
   adjudication forms a runaway spiral: evals inflate → games resign earlier →
   truncated outcome-dominated trajectories inflate evals further.  The
   `d8t-3al` collapse: 60%→97% resignations, ~27-ply games, entry net 0/400 vs
   every opponent — while **gradient norms stayed nominal throughout** and PSQT
   material stayed pinned.  Frozen generation tolerates adjudication (no loop).
2. **Keep TD targets on current weights.**  Epoch-refresh actors ship scores up
   to a refresh cycle stale (~9k games learner-side vs ~8 in the merge path),
   delaying the eval-scale feedback that keeps online TD self-correcting; the
   `d8t-3al2` run drifted from 37% to 12% draws within 40k games.  The learner
   must run `--refresh-scores` (re-evaluate leaf statics with current weights
   at consume time, via `tdleaf_rebuild_record`).

**The health canary is the draw rate** (plus game length), not gradient
telemetry: healthy self-play holds a steady ~35–40% draws at d8; a sustained
slide toward decisiveness means the loop is inflating.  Both failures were
invisible to grad-norm/clip monitors.

`train.py` bakes both rules in (actors get `--no-adjudication`, the learner gets
`--refresh-scores`).  Validated by the
`material_260708-d8t-3al3` iteration: draws steady 35–40% across 188k games,
final net +23±17 over its seed, foreign anchor +80 vs classic.

### Fixed-node generation — `--nodes`

Fixed depth spends the same effort on a forced recapture and on a critical
fail-low; a clock does not, which is why timed play adapts well — but a clock is
non-deterministic and unusable at the very fast controls generation needs.
`--nodes N` budgets each move in **nodes**, which gives the clock's adaptivity
with none of its noise: single-threaded, it is exactly reproducible.

**`--depth` is the guaranteed depth in both modes** — the fixed depth without
`--nodes`, the **floor** with it.  One reading either way: *at least this deep*.
The soft budget is `N`, the hard ceiling `4N` (mirroring the time side's
`limit = max_limit/4`), and the same two triggers the clock uses move it:

- **extend** — the root fails low against the last completed iteration: double
  the budget, capped at half the ceiling, up to 3 times
- **reduce** — the root move is singular and beats alpha: halve the budget

Both are reported per run: `selfplay: node budget 4000/move — 629 extends, 176
reductions over 8 games`.  If neither fires, the budget is doing nothing a fixed
depth would not have done.

**Why the floor exists.**  A constant node budget buys monotonically *more*
depth as the game goes on, because branching falls as pieces come off.  Without
a floor it searches **shallowest in the opening** — where a mistake costs the
whole game — and deepest in the endgame, the inverse of what a clock produces.
Measured at 4000 nodes with no floor:

| ply | 0–19 | 20–39 | 40–59 | 60–79 | 80–99 | 100–119 | 120–139 |
|---|---|---|---|---|---|---|---|
| mean depth | **7.3** | 7.5 | 7.8 | 8.5 | 8.5 | 8.9 | **9.2** |

— i.e. *below* the depth-8 baseline it was calibrated against, exactly where it
matters most.  A clock only partly fixes this: constant time per move is roughly
constant nodes per move, so depth rises under a clock too; the front-loaded
opening budget offsets it without reversing it (and at 3+0.05 that front-load is
only ~1.5×).

**Calibration, m260720 net, 10 games, hash 128, frozen, floor = `--depth 8`:**

| mode | wall | mean depth | min | by ply: 0–19 → 120–139 |
|---|---|---|---|---|
| `--depth 8` | 6.6 s | 7.99 | d8 | 8.0 → 8.0 |
| `--depth 8 --nodes 4000` | 12.2 s | 8.87 | **d8** | 8.3 → 9.6 |
| `--depth 8 --nodes 8000` | 20.0 s | 11.29 | **d8** | 8.8 → 13.7 |

The floor holds exactly (observed depth histograms start at d8 and run to d15 /
d16), so **a node-budgeted run is never shallower than the fixed-depth run it
replaces, anywhere** — the opening keeps its depth 8 and the endgame goes deeper
for whatever the budget affords.  That also keeps a fixed-node leg comparable to
the whole fixed-depth chain history, which is worth a great deal on its own.

The cost is real: `--nodes 4000` runs **1.85× the wall clock** of `--depth 8`.
A node budget *equalises* effort per move, the opposite of fixed depth, where a
trivial position finishes at depth 8 in very few nodes and is nearly free.

Note the extend trigger uses `search_cfg.extend_time_score`, a margin tuned for
time control.  At a 4000-node budget it fires on roughly half of all moves,
which may be too eager — that margin is the first thing to tune if the depth
distribution looks wrong.

`--nodes` also interacts with the TT carryover below: with the hash no longer
cleared between games, nodes-to-reach-depth falls as the table warms, so the
achieved depth drifts *upward* over a run.  Log the depth distribution.

**UCI:** `go nodes <x>` is implemented (it is standard UCI), so `match.py
--nodes1/--nodes2` rates at fixed nodes.  That makes ratings **load-independent**
— matches can run at any concurrency and stay comparable, which the 3+0.05
gauntlets are not (`history/Online_Learning_Investigation.md` 7.8).

### Online learning rate — `--lr-scale`

The effective step at both ends of the hybrid loop is
`lr_scale x warmup_factor x SECTION_LR0`.  The two phases share the
`TDLEAF_ADAM_*_LR0` constants and differ only in `lr_scale` — and **since
2026-09-15 they no longer differ at all**: one LR set, both phases at scale 1.0.

| phase | flag | default |
|---|---|---|
| offline (`--batch-train`) | `--bt-lr` | **1.0** |
| online (generation) | `--lr-scale` | **1.0** |

⚠️ **Converting figures from the chain history.**  Before 2026-09-15 offline ran
at 0.25 and online at 1.0 against constants **4× larger** than the current ones.
The `TDLEAF_ADAM_*_LR0` values were rescaled to 0.25× so the offline product is
unchanged while the **online phase dropped 4×**.  Any absolute LR quoted from a
run before that date must be divided by 4 to compare with today's constants, and
any "online cost" figure from Parts 6–7 was measured at 4× the current online LR
— damage scales as η, so expect roughly a quarter of it now.

`train.py --lr-scale K` and `selfplay_run.py --lr-scale K` set the online one;
it reaches the learner (the sole `.tdleaf.bin` writer), never the frozen
actors, and is range-checked to `0 <= K <= 4`.  At the default 1.0 no flag is
passed and the call is bit-identical to previous behaviour.  It is recorded in
the run sidecar as `lr_scale` and is deliberately **not** inherited through
`--continue`.

Because actors are frozen and refreshed from the learner, `K = 0` is *not*
"generation without learning off to the side" — it is generation from a net
that never drifts, i.e. a fixed-net corpus dump.  The reason to reach for this
knob is the equilibrium documented in `history/Online_Learning_Investigation.md` 7.9:
the online phase reliably costs ~−126 Elo and the offline phase reliably
recovers ~+139, so the loop's yield is the small difference between two large
stable numbers, and `K` is the only cheap handle on the first of them.

### Generation throughput

Two things dominate wall-clock generation speed, both measured in
`docs/history/Generation_Throughput.md`:

1. **Hash size (`--hash`, default 128 MB) and the per-game wipe.**  Under frozen
   weights the hash tables are **no longer cleared between games** — probes match
   on the full 64-bit Zobrist key, so an entry surviving from an earlier game is
   a genuinely identical position and its score is still valid.  That is worth
   **+34% at depth 8 / 14 actors** (6.02 against 4.49 games/s) and lands within
   3% of what a 16 MB table gave, at full table size.
   Shrinking the table to 16 MB is the alternative route to the same throughput,
   but a fixed-depth A/B put Hash 128 at **+8.9 ± 11.4 Elo** (a 95% interval, so
   1.5σ) over Hash 16, and hash size does reach search quality through TT-driven
   move ordering and pruning — so 128 MB plus no wipe gets the speed without the
   question.  See `history/Online_Learning_Investigation.md` 7.5.
   **The wipe is skipped only when weights are frozen** (`tdleaf_frozen()`), which
   train.py's actors always are.  A process that *learns* between games still
   clears: the score hash caches NNUE evaluations and the TT stores search
   scores, both weight-dependent, so reuse across a weight update would inject
   exactly the label-vintage error `--refresh-scores` exists to remove.
2. **The learner is a single-threaded ceiling** at ~13–18 games/s, and its work
   per game is *depth-independent* (`--refresh-scores` rebuilds two accumulators
   per record; it never searches).  At depth 8 and 10 the actors supply well
   under that, so it does not bind.  At depth 6 it does — actors then sit in the
   0.5 s backpressure sleep waiting on `traj_max_pending`, and adding actors
   makes it *worse*, because the extra processes take clock away from the
   learner that is setting the rate.  Watch for it by checking whether the
   `.tdg` count in `<tag>_work/traj/` is pinned near 500.

Note that per-actor `games/s` in `traj/actor_*.log` is not a work rate: a
blocked actor reports a low rate while doing nothing.

Not worth chasing on a laptop-class CPU: all-core clock throttling costs roughly
60% of ideal scaling at 16 actors, applies to any driver, and is not a
regression.

## The Hybrid Loop Workflow — `scripts/train.py`

One command per hybrid-loop iteration, run from `engine/learn/`:

```sh
cd engine/learn/
python3 train.py --tag iter3 --games 400000 --depth 8 \
    --state <consolidated>.tdleaf.bin --recompile \
    --bt-K 220 --bt-threads 8 \
    --gauntlet-epochs --gauntlet Leaf_vtdL10F10x6-ep4 Leaf_vclassic_eval
```

Chained iteration — `--continue <prev_tag>` reads `<prev_tag>_final.json` (the
sidecar written by the previous run) and defaults `--net` / `--state` /
`--gauntlet-anchors` from it, tracks `cumulative_games` across the whole chain,
and automatically adds `Leaf_v<prev_tag>-final` as a gauntlet opponent:

```sh
python3 train.py --tag iter4 --continue iter3 --games 1000000 --depth 8 \
    --bt-K 220 --bt-threads 8 --gauntlet-epochs
```

`--gauntlet-anchors <binary...>` is a **fixed opponent list** that carries forward
automatically across a `--continue` chain (e.g. `Leaf_vclassic_eval`); one-off
opponents for a single run still go in `--gauntlet` (combined with any anchors and,
under `--continue`, the auto-added previous-iteration net). See `SCRIPT_USE.md` for the
full option table, and the Obsidian `Hybrid_Loop_Runbook` note for the manual procedure
this script encodes.

### Phases

1. **Promote state** — copy `--state` (a `.tdleaf.bin`) over the live training
   state next to `--net`, after a content-hash pairing pre-flight (refuses to
   promote a `.tdleaf.bin` trained against a different base `.nnue`) and a backup
   of whatever state was live.
2. **Online generation** — self-play games at `--depth` (default 8), with
   `TDLEAF_DUMP_TSV` corpus dumping enabled; TDLeaf keeps learning throughout.
   Generation is always the actor/learner split (frozen actors + one learner,
   single optimizer — the only mode; see
   [Generation Modes](#generation-modes--internal-self-play-and-the-actorlearner-split)).
3. **Post-generation checkpoint** — the post-online `.tdleaf.bin` is saved and
   a piece-value drift canary is run against it.
4. **Assemble corpus** — dump files (plus any `--corpus` files) are
   concatenated into one `corpus.tsv`, refusing to mix game-ply-axis and
   legacy record-index corpora in one run.
5. **Threaded consolidation** — `--batch-train` runs `--epochs` (default 2)
   epochs with `--bt-threads` (default 8) within-batch parallelism, writing a
   per-epoch snapshot. With `--gauntlet-epochs`, each epoch snapshot is rated
   (default 1000 games at 1+0.01) against the net **as it stood before offline
   training** as soon as that epoch finishes — the trainer is paused
   (SIGSTOP/SIGCONT) while each ladder match runs so training never contends
   with the games for cores.
6. **Best-epoch promotion** — with the ladder, the epoch with the best Elo is
   promoted (ties → later epoch); without it, the last epoch is used.
   **If no epoch beats the pre-offline net (best ladder Elo ≤ 0), the
   pre-offline net itself is promoted** (since 2026-09-29): `picked_epoch` 0 and
   `offline_rejected: true` in the sidecar, the final's gauntlet reuses the
   `--gauntlet-tdleaf` results (same net), and the losing epochs' `.nnue` are
   kept for inspection.  `--offline-accept-negative` restores the old
   always-promote rule.  Motivation: `m260929-2e5g` read ep1 −32.8 / ep2 −30.3
   on the ladder, the depth-8 anchor agreed (−15.7), and the old rule carried the
   loss into the next leg.
7. **Compile** — a TDLEAF-off rating binary `Leaf_v<tag>-final` is compiled from
   the promoted net.
8. **Gauntlet** — the promoted net plays `--gauntlet-games` (default 1000) games
   at `--tc` (default `3+0.05`) against the resolved opponent list, and an Elo
   table is printed and logged.

Skippable phases cover the general workflows:
- `--skip-online` + `--corpus ...` — consolidate-only on existing corpora (also
  how LR/K/λ probe arms rerun on the same dumps without regenerating games;
  combined with `--force` it also resumes a crashed run from the consolidation
  phase, reusing the dump files already sitting in `<tag>_work/`).
- `--skip-train` — generate-only (games + corpora, no offline training).
- `--init-nnue [material|classical|noprior]` — initialise a fresh `--net` (and
  its companion `.tdleaf.bin`) before generating, turning the whole command
  into a start-to-finish run from a brand-new network. `material` (the bare
  flag's default) is classical-material-only PSQT; `classical` adds
  phase-interpolated piece-square tables; `noprior` is the uniform-100 cp,
  materially-blind init — see [Initialization](#initialization) above.

### Artifacts and the `<tag>_work/` archive

All artifacts are named by `--tag` and land in `learn/` and `<tag>_work/`:

| Artifact | Contents |
|---|---|
| `<tag>_final.nnue` | Consolidated, self-contained net — compile rating binaries from this |
| `<tag>_final.tdleaf.bin` | Seeds the next iteration — pairs with the **original base** `.nnue` |
| `<tag>_final.json` | Sidecar metadata: cumulative games, gauntlet anchors, epoch-ladder and final-gauntlet results — this is what `--continue` reads for the next iteration |
| `Leaf_v<tag>-final` | Compiled rating binary for the promoted net; always built (even with no gauntlet opponents, so it's ready as a future `--continue` anchor); never left resident in `run/` |
| `<netbase>.tdleaf.bin-pre<tag>` | Backup of the live state before promotion (only if `--state` was given; deleted on a successful run) |
| `<netbase>.tdleaf.bin-<tag>-online` | Post-generation online checkpoint (deleted on a successful run) |

`<tag>_work/` is a **permanent per-run archive** — it is never deleted on a successful
run. What it keeps and what gets pruned at end-of-run (unless `--keep-work` is passed,
which disables all pruning for that run):

- **Kept:** `corpus.tsv` (gzip'd), **the raw per-shard `.leaf.tsv` / `.root.tsv`
  dumps (gzip'd)**, the online-generation PGN (gzip'd) and the final-gauntlet
  PGN(s), and `train/train.log` (with the epoch-ladder and gauntlet result tables
  appended after training finishes).
- **Pruned (single-use or regenerable):** non-winning epoch `.nnue` files
  (regenerable via `Leaf_vbt --write-nnue`), epoch-ladder PGNs (their Elo is
  already captured in the log/sidecar), and epoch rating binaries.

> **The raw dumps are kept, and are not redundant with `corpus.tsv.gz`.**  They
> were pruned as "superseded by the corpus" until 2026-09-06.  They are not: the
> assembled corpus holds only the row type `--bt-rows` selected (root, by
> default) at the width `--bt-quiet-cp` cut, while the raw dumps hold **both row
> types at the full dump gate** — every `(root, leaf)` pair and every row outside
> the training cut.  Deleting them is irreversible without replaying the games,
> and it is what made `m260720-6e6g`'s leaf rows unrecoverable and forced the
> retargeting experiment to rebuild pairs from five older archives instead
> (`history/Online_Learning_Investigation.md` 7.7.1).  Costs roughly +5 GB per leg.

`--keep-epoch-states` additionally keeps **every** epoch's `.tdleaf.bin` in
`<tag>_work/train/` (default: only the promoted epoch's state survives; its
`.nnue` companion is always regenerable and is never kept either way). A failed
run's `<tag>_work/` is never pruned, so a postmortem always has the full raw
dumps and logs available.

### The `run/` invariant

**Nothing is ever executed with `engine/run/` as its working directory** — not a
rating binary, not the trainer, nothing.  `run/` holds `main_bk.dat`, and a
training or rating binary that picked up the opening book would silently bias
every result.  `match.py` is always given a resolved path, so each engine's
working directory comes from that path rather than from `run/`.

**Build training and rating binaries directly in `learn/`.**  `comp.pl` compiles
into the current directory, so from `engine/learn/`:

```sh
perl ../src/comp.pl <version> NNUE=1 TDLEAF=1 NNUE_NET=<net>.nnue
```

drops `Leaf_v<version>` right where it will run.  There is no need to build in
`run/` and copy — an earlier version of this section called that "a build-system
requirement of `comp.pl`", which was simply wrong.

`run/` is for **durable executables**: the end point of a line of work, kept for
regular play.  Transient training and rating binaries do not belong there.

`train.py` does the same: every binary it builds — the trainer, the actor, and
the `-tdleaf` / `-final` / epoch rating binaries — is compiled directly in
`learn/`.  Nothing transits `run/`.

### Current settled recipe

**Generation: online learning stays ON.**  The actor/learner split with the learner
learning as it consumes — never `TDLEAF_FREEZE=1` — is the recipe of record, and it
is what `train.py` does by default.  Frozen generation was tried as a production
mode and is closed at both depths: at d8 with a mature chain behind it, a frozen
500k-game iteration returned **+7 Elo against +53** for the learning iteration
before it on 1.7× the games, and its offline consolidation made validation MSE
*rise* at every epoch — a frozen generator labels positions with evaluations the
seed already reproduces, so there is nothing for consolidation to find.  See
`history/Online_Learning_Investigation.md` Part 6.

Two consequences worth internalising before tuning anything online:

- **Do not optimise the online phase's own Elo.**  It is reliably negative (−17 to
  −32 per iteration) while the iteration still nets +24 to +53 — the online phase
  is a hypothesis generator whose product is the *corpus*, and scoring it on its
  own strength is scoring a hypothesis before the data are in.  Judge iterations
  only by the total against a **foreign anchor**; family matches compress real
  gains by roughly 5×.
- **Direction quality, not displacement magnitude, is the axis.**  Every knob that
  reweighted or rescaled the online update — stack-norm alpha, per-feature
  vote normalisation, batch size — was rejected on production A/B.  `TDLEAF_BATCH_SIZE
  = 8` is now measured as the optimum.  The one clean magnitude lever never tested
  in isolation is a uniform LR scale (recipe parked in `history/Online_Learning_Investigation.md`
  6.17).

**The corpus window draws each prior leg's RAW DUMPS, not its assembled corpus.**
Since 2026-09-06 every leg archives its own `<tag>.<pid>.{leaf,root}.tsv.gz`, and
those are what the window uses: they hold only that leg's own games.  A leg's
`corpus.tsv.gz` is the *assembled window*, so for any leg from `m260720-6e6g`
onward it already contains four older corpora — windowing on it draws them
twice.  Dedup removes the duplicate rows, but the Bresenham quotas are set
*before* dedup so the budget under-delivers, and the re-weighting costs exactly
the game diversity A1 measured at ~45 Elo.  Legs predating the change have no
raw dumps and fall back to `corpus.tsv.gz` (which for them *is* their own dump,
the window feature being newer); train.py logs a warning when that fallback
happens alongside more than one other source, and `--corpus-window 1` is the
safe choice in that case.

**Corpus weighting when legs differ in size — `--corpus-weight`.**  The row
budget splits *evenly across sources* by default, which means every **iteration**
contributes equally.  While every leg was 500k games that was also proportional,
so the choice never mattered; with unequal legs it bites.  A 300k-game leg
windowed with two 100k-game legs ends up at **30 rows/game for the fresh games
against 91 for the stale ones** — the freshest generator down-weighted 3:1,
which is backwards given that corpus labels distil their generator (7.3).
`--corpus-weight game` splits proportionally instead, levelling it to ~54/53/57.

Neither rule is universally right: even-per-source protects the multi-generation
mixture when one leg dwarfs the rest (a single 2M-game leg would take ~83% of the
budget under `game`, losing the diversity A1 measured at +45), while `game` stops
a small stale leg outweighing a large fresh one.  train.py logs a NOTE whenever
the per-game weights differ by ≥1.5×.

Note what neither setting changes: **the number of distinct games**.  The
Bresenham sampler spreads within each source, so any quota above ~1 row/game
touches every game — `m260720-6e6g`'s sidecar records `corpus_games = 2,499,993`
for a 5 × 500k window.  The split controls rows *per* game, not which games.

**Epochs: 2 is calibrated for a DAMAGED start.**  The productive epoch count
tracks how much repair the offline pass has to do.  From a net damaged by its
online phase (the normal production case — `6e6g` entered offline training at
+4.2 against classic) epoch 2 finishes what epoch 1 began, and the ladder picks
it.  From an **undamaged or lightly-damaged** seed — any `--skip-online`
re-consolidation, or a leg whose online phase behaved — epoch 1 reaches the
ceiling and **epoch 2 costs 14–20 Elo** (`history/Online_Learning_Investigation.md`
7.7.4).  `--gauntlet-epochs` protects the promoted net by picking the best
epoch, but it pays for a wasted epoch to do it; pass `--epochs 1` when the seed
is not damaged.

**Consolidation: train on root rows only — now the `train.py` default.**  Leaf rows
(`depth == 0`, labelled with the generator's own static eval) are ~54% of every
corpus and are worse than useless at the margin: at a fixed row budget, root-only
beat leaf-only by **+35.6 ± 11.0 head-to-head** and beat the natural mix by **+46
Elo** on the classical anchor.  `--bt-rows root` is the default; the budget and the
corpus-window quotas count only the selected row type, so the filter shrinks the
corpus rather than silently shrinking the training set.  Note the archived
`corpus.tsv.gz` then holds root rows only — pass `--bt-rows both` to keep the full
mix for later re-analysis.  Caveat worth knowing before over-reading this: the
outcome/eval blend was calibrated on the *mixture* and has never been retuned per
row type (`docs/history/Offline_Learning_Investigation.md` Part 3.5).

**Consolidation: use a multi-iteration corpus — also the `train.py` default.**
Consolidating one iteration's own ~90M-row dump measurably leaves Elo on the table.
Row-matched arms (identical rows, epochs, optimizer steps and wall clock, differing
only in how many distinct games the rows came from) put **500k games at +112.9 and
2.5M games at +148.7** against the classical anchor — **+45 Elo head-to-head, for
zero extra compute and zero new games**, since the archived
`<tag>_work/corpus.tsv.gz` files are already on disk.  See
`docs/history/Offline_Learning_Investigation.md` Part 2.

`train.py --corpus-window N` (default **4**) implements this: under `--continue` it
walks the chain, pulls each ancestor's archived corpus, and splits a fixed row
budget (`--corpus-rows`, default = this run's own dump size) evenly across the
sources — so the window changes *which* games the rows come from, not how many, and
epoch cost is unchanged.  `--corpus-window 0` restores the pre-A1 behaviour.
Assembly renumbers `gid`s per source, which is **required for correctness**, not
just tidiness: raw dump gids are `(pid & 0xFFF) << 20` plus a counter, so the same
gid recurs across iterations and a naive concatenation would fuse two unrelated
games into one `endply` / validation-split unit.

Two practical notes.  **Label staleness:** a corpus is labelled by its *generator* —
the **previous** iteration's promoted net — so judge staleness by that Elo, not the
iteration's own (getting this backwards is what silently put a 75-Elo-stale corpus
into the A1 arm).  `--corpus-window-max-stale` filters on it; the generator Elo of
every source is logged either way.  **Row counts are cached** next to each archive as
`corpus.tsv.gz.rows`, so the first windowed run pays one extra decompress per
archive and later runs do not.

**Consolidation:** `--bt-K 220` with the default pure λ-return target is the current
recipe: `--bt-lambda` and `--bt-leaf-lambda` default to `1.0` and stay dormant scale
knobs, and `--bt-td-lambda` (default `TDLEAF_LAMBDA` = 0.985) is the single knob of
record for how fast the outcome term's weight decays away from the game end.
`--bt-threads 8` (the default) gives single-process, staleness-free consolidation
speed. When calibrating `--bt-td-lambda` on a **new** corpus, don't reuse a value
blindly — check the trainer's printed mean decay and pick a value that lands the mean
outcome weight mass around **0.25–0.33** (see
[Recalibrating K/λ](#recalibrating-kλ-reproducing-the-analysis) below).

### Practical guidance

- **Rate by gauntlet**, 500–1000 games vs a fixed panel; never by validation-MSE
  *level*. The MSE trajectory *shape* is still useful live: smooth = healthy
  optimizer, oscillating = step-size trouble.
- Select the epoch by ladder (`--gauntlet-epochs`), not by assuming the last
  epoch — the best epoch has repeatedly landed mid-run rather than at the final
  epoch. A single 1000-game ladder point can swing ~±30 Elo — read the shape,
  replicate before trusting any single-point peak.
- Depth 8 generation is recommended (data-quality lever; the save-I/O overhead
  amortizes to ~10% at depth 8 vs ~13% at depth 6).
- Fresh-generation data first; add older corpora only as controlled arms.
- Check the drift canaries between checkpoints with `diff_tdleaf_checkpoints.py`
  (per-stack fc2_bias, stack-0 fc2_w[13]/[27], FC0 passthrough-row mean). Some
  movement is *productive* (material/positional learning) — judge by gauntlet,
  not by drift alone.
- Measure the promoted net vs. the fixed cross-family anchor **directly**: Elo
  chained through a family member reads optimistic relative to a direct
  measurement.
- Use `--continue <prev_tag>` and `--gauntlet-anchors` for chained iterations
  instead of hand-copying `--net` / `--state` / opponent flags between runs —
  the sidecar keeps the chain's cumulative game count and opponent panel
  consistent automatically.

---

## Reference

### File Structure

| File | Contents |
|------|----------|
| `src/tdleaf.h` | Hyperparameters, `TDRecord`, `TDGameRecord`, function declarations |
| `src/tdleaf.cpp` | PV walking, TD error computation, gradient backprop hooks |
| `src/nnue.cpp` | FP32 shadow arrays, forward pass, gradient accumulation, weight save/load |
| `src/nnue.h` | `NNUEActivations` struct, TDLeaf function declarations |
| `src/nnue_batch_train.cpp` | Offline batch trainer (`--batch-train`): supervised training on quiet-position TSV corpora, λ-blend targets, within-batch thread parallelism (`--bt-threads`) |

### Data Structures

#### `TDRecord` (per-ply snapshot, stored in `TDGameRecord`)

```cpp
struct TDRecord {
    int16_t acc [2][NNUE_HALF_DIMS];   // raw accumulator [perspective][dim]
    int32_t psqt[2][NNUE_PSQT_BKTS];  // PSQT sums [perspective][bucket]
    int     score_stm;                 // search score (cp, side-to-move POV)
    int     score_root_stm;            // root search score (engine POV, cp) — feeds
                                        //   UCI self-adjudication only, not gradients
    int     stack;                     // layer-stack index (piece_count-1)/4
    bool    wtm;                       // White to move at the leaf position
    bool    root_wtm;                  // White to move at the ROOT (recorded) position —
                                        //   alternates per-record under internal self-play
    int     game_ply;                  // 1-based game-ply of the root position; the gap
                                        //   between consecutive records (2 in the two-
                                        //   process harness, 1 under internal self-play)
                                        //   drives the λ^dply trace decay
    float   id_score_variance;         // variance of last TD_ID_HIST ID-depth scores (cp²)
    int     ft_idx[2][NNUE_MAX_FT_PER_PERSP]; // active FT feature indices
    int8_t  n_ft[2];                   // active feature count per perspective
    position pos;                      // leaf position (trajectory learner rebuild)
    // Corpus-dump fields (TDLEAF_DUMP_TSV — see "Corpus Dumping" below):
    position root_pos;                 // root snapshot (filled only when dumping)
    int      root_static;              // root STATIC eval, STM POV (root quietness test)
    int8_t   id_depth;                 // achieved ID depth (root-row depth column)
};
```

#### `TDGameRecord`

```cpp
struct TDGameRecord {
    TDRecord plies[MAX_GAME_PLY];   // one per half-move (max 400)
    int      n_plies;               // plies recorded so far
    int8_t   engine_color;          // root STM at every recorded ply (-1=unset, 0=black,
                                     //   1=white); maps "engine won/lost" to a white-POV
                                     //   result for UCI self-adjudication
};
```

One global instance in `game_rec`; `n_plies` reset to 0 at game start.

### PV Leaf Score

`tdleaf_record_ply` walks the PV from the root accumulator using `nnue_record_delta` /
`nnue_apply_delta`, then calls `nnue_evaluate(leaf_acc, leaf_wtm, pc)` to get the leaf
score. `leaf_wtm = root_wtm XOR (pv_len & 1)` — the side to move at the leaf flips once
per ply walked.

The score is always stored from the leaf's side-to-move perspective (`score_stm`).
`tdleaf_update_after_game` converts to White's perspective as:
`score_white = leaf_wtm ? score_stm : -score_stm`.

To verify correctness at build time:

```sh
perl comp.pl 2026_03_09a NNUE=1 TDLEAF=1 TDLEAF_CHECK_SCORE=1
```

This prints `direct` (NNUE leaf eval) vs `propagated` (root score with per-ply sign flip)
for every ply, flagging differences > 300 cp.

### Gradient Flow

```
FC2 output (positional)
  → ∂/∂(positional) via cp_factor and wtm_sign
  → FC2 weights/bias
  → CReLU backward → FC1 pre-activation
  → FC1 weights/bias
  → dual-activation backward (SqrCReLU + CReLU on FC0 outputs 0–14)
  → FC0 pre-activation
  → FC0 weights/bias
  → SqrCReLU backward on accumulator pairs
  → g_acc[2][1024]  (gradient w.r.t. each accumulator unit per perspective)
  → FT weight rows for each active feature index (sparse)
  → PSQT weight rows for each active feature index (sparse)
```

The step size for each layer is governed by the Adam LR schedule. Six separate LRs,
each sized to ~0.001 × median(|w|) of the corresponding weight section:
`TDLEAF_ADAM_LR0` (FC0/FC1 weights), `TDLEAF_ADAM_FC2_LR0` (FC2 weights — separate
because the 32→1 fan-in gives FC2 weights far higher leverage), `TDLEAF_ADAM_FC_BIAS_LR0`
(FC biases — int32 scale ~1500), `TDLEAF_ADAM_FT_LR0` (FT weights — int16 scale),
`TDLEAF_ADAM_FT_BIAS_LR0` (FT biases — hedged below the median-rule value to limit
dying-ReLU risk from update frequency asymmetry: biases ~200×/game vs FT weights ~8/5000g),
and `TDLEAF_ADAM_PSQT_LR0` (PSQT — int32 scale ~13000, the sole material channel).
See [Adam Optimizer](#adam-optimizer) above.

### Hooks in Existing Code

| Location | Change |
|----------|--------|
| `src/define.h` | `#ifndef TDLEAF / #define TDLEAF 0 / #endif` |
| `src/chess.h` — `game_rec` | `TDGameRecord td_game` inside `#if TDLEAF` |
| `src/chess.h` — `tree_search` | `int id_scores[TD_ID_HIST]; int id_score_count;` (TD_ID_HIST=4) for ID history |
| `src/nnue.cpp` — `nnue_load()` | Calls `nnue_init_fp32_weights()` inside `#if TDLEAF` |
| `src/search.cpp` — search start | `id_score_count = 0;` reset at the start of each search |
| `src/search.cpp` — after each ID iteration | Appends current `g` to `id_scores[]` ring, increments `id_score_count` |
| `src/main.cpp` — after NNUE/TDLeaf load | `nnue_extract_piece_values()` computes PSQT-derived material values for the startup banner (report-only under `NNUE_FIXED_PIECE_VALUES`, the default — does not overwrite `value[]`) |
| `src/main.cpp` — after `ts.search()` | `tdleaf_record_ply()` with root acc + PV + `id_scores` + `id_score_count` |
| `src/main.cpp` — `game.over = 1` sites | `tdleaf_update_after_game()` |
| `src/main.cpp` — `new_game` / `setboard` | `td_game.n_plies = 0` |
| `src/Leaf.cc` | `#if TDLEAF #include "tdleaf.cpp" #endif` |
| `src/comp.pl` | `TDLEAF=1` flag → `-D TDLEAF=1` |

### Diagnostic Flags

**Compile-time** (`-D` on the `comp.pl` line):

| Flag | Effect |
|------|--------|
| `TDLEAF=1` | Enable all learning code |
| `TDLEAF_READONLY=1` | Load weights but skip gradient updates (inference only) |
| `TDLEAF_CHECK_SCORE=1` | Print direct vs propagated leaf score on every ply |
| `TDLEAF_LOG_STEP_CLIPS=1` | Per-batch step-clip telemetry to `tdleaf_telemetry.log` |
| `PVTRUNC_DIAG=1` | PV-walk telemetry: exact `pv_len` histogram, walk-stop reason, root PV provenance (resolved vs fail-high stub), aspiration exit reasons, leaf-vs-root correspondence, leaf-match gate retention |
| `TDLEAF_BATCH_SIZE_DEFAULT=N` | Override the mini-batch size without editing `tdleaf.h` |
| `TDLEAF_LEAF_MATCH_CP_DEFAULT=N` | Override the leaf-match gate (0 disables) |
| `SCORE_HASH_OFF=1` | Force every score-hash probe to miss.  Used to rule the score hash **out** as a cause of the leaf/root mismatch — it was not the cause |
| `FAIL_SOFT_DIAG=1` | Return the true best score instead of clamping to `[alpha,beta]`.  Also ruled **out** |
| `WIDEWIN=N` | Root aspiration half-window in cp (default 15).  ⚠️ The narrow window is load-bearing for strength: replacing it with `(-MATE,+MATE)` for every iteration measured **−444.74 ± 26.25 Elo** at fixed d8 (~13:1), confirming the `search.cpp` warning (`Learning_Investigation.md` §1 R arm 1) |

**Runtime environment** — this is the *entire* allowlist.  `tdleaf_check_env()`
runs at `main()` entry in every TDLEAF build, logs the effective training config
(K, λ, per-section LRs, batch size), and **hard-errors on any other `TDLEAF_*`
variable**, including retired ones left over in a shell.  Adding a new one
requires adding it to the allowlist in `src/tdleaf.cpp` or the binary refuses to
start.

| Variable | Effect |
|----------|--------|
| `TDLEAF_FREEZE=1` | Play and dump normally, but skip all weight updates and `.tdleaf.bin` writes (frozen actors; generate-only controls) |
| `TDLEAF_DUMP_TSV=<prefix>` | Dump root + leaf training corpora during play |
| `TDLEAF_DUMP_QUIET_CP=<cp>` | Quiet gate for the dump (default 60) |
| `TDLEAF_DUMP_MAX_CP=<cp>` | \|cp\| cap for the dump (default 1500) |
| `TDLEAF_CHECK_ACC=1` | Diagnostic: verify walked-vs-rebuilt leaf accumulators per record |
| `TDLEAF_TRACE_UPDATE=<file>` | Diagnostic: per-record gradient trace in exact hex |

### Recalibrating K/λ (Reproducing the analysis)

`K` and `λ` were originally calibrated empirically from self-play games using
maximum-likelihood sigmoid fitting (for `K`) and autocorrelation/decay fitting (for
`λ`) — see `docs/history/TRAINING_HISTORY.md` for the methodology and results that
produced the current `K = 220 cp` default and the original `λ ≈ 0.98995` value —
later revised to `λ = 0.985` from offline batch-training convergence testing (see
`docs/history/TRAINING_HISTORY.md`). The same pipeline is
reusable to recalibrate either value against a new corpus of self-play or reference
games:

```sh
# 1. Extract per-position parquet from the PGN directory (≈3–5 min for 200K games)
python3 scripts/extract_positions.py \
    --pgn-dir learn/pgn/nn-fresh-260410 \
    --out     learn/positions.parquet \
    --max-games 200000

# 2. Run calibration analysis and generate plots
python3 scripts/analyze_calibration.py \
    --input   learn/positions.parquet \
    --out-dir learn/calibration_plots \
    --stage 5 6
```

Output: `calibration_K.png` (NLL curve, reliability diagram, sigmoid comparison),
`lambda_decay.png` (4-panel autocorrelation and predictiveness plots), `summary.txt`.

For recalibrating `--bt-td-lambda` specifically (the offline result-decay knob) on a
new corpus, this parquet pipeline isn't required — the batch trainer itself prints its
mean decay per run; see [Current settled recipe](#current-settled-recipe) above for
the target mean-outcome-mass range.

---

## Self-Play Driver

`scripts/selfplay_run.py` drives a standalone actor/learner generation run: frozen
actor engines play internal self-play and emit `.tdg` trajectories while one learner
owns the optimizer — see [Quick Start](#quick-start) above.  (The older interactive
`training_run.py` manager is archived under `scripts/older/`.)

`scripts/train.py` drives one full hybrid-loop iteration end to end: online generation
with corpus dumping → single-process, within-batch-threaded offline consolidation
(`--bt-threads`) → best-epoch promotion → gauntlet. It also supports `--continue
<prev_tag>` to chain a run's `--net` / `--state` / `--gauntlet-anchors` and cumulative
game count from a prior run's `<prev_tag>_final.json` sidecar. See
[The Hybrid Loop Workflow](#the-hybrid-loop-workflow--scriptstrainpy) above for the
full walkthrough.

`scripts/compare_nnue_learning.py` compares a `.tdleaf.bin`
file against the baseline `.nnue` and shows FC, FT, and PSQT weight statistics.

`scripts/diff_tdleaf_checkpoints.py` diffs two `.tdleaf.bin` checkpoints section
by section (piece values, FC/FT/PSQT movement) — the drift-canary monitor.
