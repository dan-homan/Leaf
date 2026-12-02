#!/usr/bin/env python3
# Leaf chess engine — training and analysis tooling.
# Copyright (C) 2026 Daniel C. Homan
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.  See the LICENSE file at the root of this repository.
"""
selfplay_run.py — Stage 1 actor/learner training driver.

N frozen actor processes play internal self-play games (--selfplay --traj-out)
and emit per-game .tdg trajectories; ONE learner process (--learn-stream)
consumes them in arrival order and owns the optimizer — a single .tdleaf.bin
writer, no multi-writer merge in the training hot path.

Weight refresh is epoch-style: the learner's --tdleaf-out IS the live state
file the engine loads at startup (atomic tmp+rename saves), so actors simply
exit after --games-per-actor games and are respawned by this driver, reloading
the latest state.  Each respawn gets a fresh deterministic opening shuffle
(seed = base + generation) over its stripe of the book.

Run from learn/ with a training binary installed there, e.g.:

    python3 selfplay_run.py --binary Leaf_vtrain_hl_a \
        --epd training_openings.epd --actors 8 --depth 8 \
        --games-per-actor 1000 --total-games 100000 --traj-dir traj_run1

The learner inherits the parent env (e.g. TDLEAF_DUMP_TSV for corpus dumping);
actors are forced frozen (TDLEAF_FREEZE=1).  Stop early by creating
<traj-dir>/STOP.
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def log(msg):
    print(f"[selfplay_run {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True,
                    help="Training binary (in cwd) with --selfplay/--learn-stream")
    ap.add_argument("--epd", required=True, help="Opening book EPD")
    ap.add_argument("--actors", type=int, default=4)
    ap.add_argument("--hash", type=int, default=128,
                    help="Per-process hash size in MB (default 128).  16 MB is "
                         "~25%% faster at depth 8 (the tables are wiped once per "
                         "game, so an oversized table is pure per-game cost), "
                         "and that is why it was briefly the default -- but a "
                         "fixed-depth A/B measured Hash 128 at +8.9 +- 11.4 Elo "
                         "over Hash 16 (same net and binary both sides, 2000 "
                         "games): consistent with zero, but the point estimate "
                         "favours the larger table and hash size does reach "
                         "search quality through TT-driven move ordering and "
                         "pruning.  Generated corpora currently measure worth "
                         "ZERO (Online_Learning_Investigation.md 7.3), so the "
                         "throughput is not worth the confound.  Revisit if "
                         "generation becomes productive again; see "
                         "docs/history/Generation_Throughput.md.")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--nodes", type=int, default=0,
                    help="Node budget per move (0 = fixed depth, the default). "
                         "With a budget, --depth becomes a ceiling and the "
                         "search adapts: it extends on a failing-low root and "
                         "halves on a singular reply, the same triggers a clock "
                         "uses, but deterministic.  ~4000 nodes reproduces the "
                         "mean achieved depth of --depth 8 on the m260720 net, "
                         "at ~1.8x the wall clock -- fixed depth lets trivial "
                         "positions finish cheaply, a node budget spends the "
                         "full allowance on them (reaching d20-30) instead")
    ap.add_argument("--eval-noise", type=int, default=0, metavar="CP",
                    help="Positional-uncertainty perturbation for the ACTORS "
                         "(0 = off, the default).  A zero-mean offset of sd CP "
                         "centipawns added to the static eval, keyed on the "
                         "pawn structure alone, so it is constant across every "
                         "non-pawn move and perturbs which pawn structure the "
                         "engine steers toward rather than its tactics.  "
                         "Diversifies the position distribution: at 5cp every "
                         "game already diverges from the unperturbed line by "
                         "ply 1.  Free below ~10cp (0 +/- 10 Elo at 4000 games) "
                         "and costly above (-17 at 15, -66 at 40), because a "
                         "choice compares two structures so the distortion has "
                         "sd CP*sqrt(2).  Labels are CLEAN: statics are recorded "
                         "without the offset and the actor subtracts the PV "
                         "leaf's offset from the root search score (fixed "
                         "2026-09-23; before that the root score stayed noisy). "
                         "Measured NOT to move draw rate, and at 20-30cp NOT to "
                         "raise the TD error the trace carries -- a diversity "
                         "knob, not a fix for the sharpness drift.")
    ap.add_argument("--psqt-noise", type=float, default=0.0, metavar="FRAC",
                    help="PSQT pattern perturbation for the ACTORS (0 = off, the "
                         "default): the POSITIONAL part of each (piece type, PSQT "
                         "bucket) group of PSQT entries is scaled by (1+eps), "
                         "eps ~ N(0, FRAC), material left exactly alone.  "
                         "Directional where --eval-noise is not: every actor of "
                         "one refresh generation shares the SAME draw (seed = "
                         "--psqt-noise-seed + generation), so a batch of games tests the same "
                         "48 hypotheses.  Needs --psqt-noise-ref.  Labels stay "
                         "clean: the learner never carries it and "
                         "--refresh-scores removes it exactly")
    ap.add_argument("--psqt-noise-seed", type=int, default=None, metavar="N",
                    help="base seed for the --psqt-noise draws (default: --seed); "
                         "generation g draws with N + g.  Set it to vary the "
                         "hypotheses while keeping the openings paired")
    ap.add_argument("--psqt-opponent", choices=("same", "clean", "anti"), default="anti",
                    help="who the --psqt-noise hypothesis plays against (default "
                         "anti).  same: both sides hold it -- measured to ENACT "
                         "the hypothesis, the trace follows eps whatever its "
                         "sign.  clean: side A +eps vs the unperturbed net, "
                         "side A alternating colour over paired openings -- "
                         "the outcome scores the hypothesis against the current "
                         "net.  anti: +eps vs -eps, the antithetic pair")
    ap.add_argument("--pair-openings", action="store_true",
                    help="two-sided --psqt-opponent only: play each opening "
                         "twice with side A on either colour, for a pentanomial "
                         "Elo of the hypothesis (the measurement arms use it).  "
                         "Off by default, so a learning leg keeps exactly the "
                         "opening sequence of an unperturbed leg with the same "
                         "--seed")
    ap.add_argument("--psqt-noise-ref", default=None, metavar="FILE",
                    help="usage-weighted PSQT material reference for --psqt-noise, "
                         "from scripts/psqt_decomp.py --write-ref")
    ap.add_argument("--games-per-actor", type=int, default=1000,
                    help="Actor respawn cadence = weight refresh interval")
    ap.add_argument("--total-games", type=int, required=True,
                    help="Learner stops after consuming this many games")
    ap.add_argument("--traj-dir", default="traj",
                    help="Trajectory handoff directory (created if missing)")
    ap.add_argument("--pgn-dir", default=None,
                    help="Write the games played to PGN in this directory, one "
                         "file per actor generation (actor_<slot>_g<gen>.pgn), "
                         "with fastchess-shaped {score/depth time} comments.  "
                         "Costs <0.5%% of actor wall clock and ~3.9 KB/game.  Off "
                         "by default here; train.py turns it on.")
    ap.add_argument("--tdleaf-out", default=None,
                    help="Learner state file (default: binary's companion "
                         ".tdleaf.bin next to it — the live state)")
    ap.add_argument("--publish", default=None,
                    help="Optionally bake a .nnue here every --publish-every games")
    ap.add_argument("--publish-every", type=int, default=512)
    ap.add_argument("--publish-stamped", action="store_true",
                    help="Keep every bake as <base>-<games>g.nnue instead of "
                         "overwriting one file -- gives a rateable ladder of the "
                         "online trajectory (7.10)")
    ap.add_argument("--seed", type=int, default=1,
                    help="Base opening-shuffle seed")
    ap.add_argument("--delete-consumed", action="store_true",
                    help="Learner deletes consumed .tdg (default: archive to done/)")
    ap.add_argument("--opt-reset", action="store_true",
                    help="Learner discards the Adam moments inherited from the "
                         "offline batch trainer and restarts bias correction "
                         "from this session's step count (7.10)")
    ap.add_argument("--grad-norm", action="store_true",
                    help="Normalise the accumulated gradient by positions in the "
                         "step (mean, not batch sum), so the scale no longer "
                         "depends on batch size (7.10)")
    ap.add_argument("--sparse-snr", type=float, default=0.0, metavar="F",
                    help="Learner: apply only the top fraction F of each weight "
                         "section, ranked by Adam |m/sqrt(v)| (0 = off).  See "
                         "TRAINING.md 'Sparse online updates'")
    ap.add_argument("--sparse-agree", type=float, default=0.0, metavar="TAU",
                    help="Learner: apply only weights whose per-game gradient "
                         "signs agree, |pos-neg| >= TAU x denominator (0 = off)")
    ap.add_argument("--noise-scale", action="store_true",
                    help="Learner: log the gradient noise scale B_noise/B per "
                         "section every 20 steps (telemetry; per-game buffering)")
    ap.add_argument("--sparse-shrink", type=float, default=0.0, metavar="Z0",
                    help="Learner: scale each online step by max(0, 1-(Z0/z)^2), z its "
                         "Adam |m/sqrt(v)| in noise sigmas for its update count "
                         "(soft variant of --sparse-z; 0 = off)")
    ap.add_argument("--sparse-z", type=float, default=0.0, metavar="K",
                    help="Learner: apply only weights whose Adam |m/sqrt(v)| beats "
                         "zero-mean noise at K sigma for their update count (0 = off)")
    ap.add_argument("--sparse-agree-min", type=int, default=0, metavar="N",
                    help="--sparse-agree denominator: 0 = games in the batch "
                         "(strict AND-mask), N = max(games touching, N)")
    ap.add_argument("--outcome-r2", action="store_true",
                    help="Learner: log the leaf statics' outcome R2 per window "
                         "(telemetry; implied by --lr-sched)")
    ap.add_argument("--lr-sched", action="store_true",
                    help="Learner: reduce-on-plateau online rate schedule -- cut "
                         "--lr-scale when the outcome R2 stops improving "
                         "(TRAINING.md 'Online rate schedule')")
    ap.add_argument("--lr-sched-window", type=int, default=None, metavar="GAMES")
    ap.add_argument("--lr-sched-min-windows", type=int, default=None, metavar="N")
    ap.add_argument("--lr-sched-every", type=int, default=None, metavar="N")
    ap.add_argument("--lr-sched-t", type=float, default=None, metavar="T")
    ap.add_argument("--lr-sched-delta", type=float, default=None, metavar="R2")
    ap.add_argument("--lr-sched-factor", type=float, default=None, metavar="F")
    ap.add_argument("--lr-sched-floor", type=float, default=None, metavar="LR")
    ap.add_argument("--lr-sched-out", default=None, metavar="FILE",
                    help="Learner writes its schedule state/history JSON here")
    ap.add_argument("--lr-scale", type=float, default=1.0,
                    help="Uniform multiplier on every online Adam/RMSProp step "
                         "(default 1.0 = unchanged), mirroring --bt-lr offline. "
                         "Below 1.0 the learner drifts less per game, so the "
                         "actors it refreshes stay closer to the starting net; "
                         "see docs/history/Online_Learning_Investigation.md 7.9")
    ap.add_argument("--refresh-scores", action="store_true",
                    help="Learner re-evaluates leaf statics with CURRENT weights "
                         "at consume time (Flavor A).  Recommended: without it, "
                         "trajectory scores lag the learner by up to a refresh "
                         "cycle, delaying the eval-scale feedback that keeps "
                         "online TD self-correcting — the d8t-3al2 run drifted "
                         "to 12%% draws (healthy runs hold ~37%%) within 40k "
                         "games from exactly this lag.")
    ap.add_argument("--adjudicate", action="store_true",
                    help="Enable actor resign/draw adjudication.  OFF by default "
                         "to match the recipe (train.py generation passes "
                         "--no-adjudication): with learning in the loop, "
                         "adjudicated games form a feedback spiral — evals grow "
                         "more extreme, resignations come earlier, truncated "
                         "outcome-heavy trajectories push evals further "
                         "(d8t-3al collapsed this way: 60%%→97%% resignations, "
                         "27-ply games, entry net lost 400/400).")
    args = ap.parse_args()

    if args.psqt_noise > 0 and not args.psqt_noise_ref:
        sys.exit("--psqt-noise needs --psqt-noise-ref (scripts/psqt_decomp.py --write-ref)")

    binary = Path(args.binary)
    if not binary.is_file():
        sys.exit(f"binary not found: {binary}")
    traj = Path(args.traj_dir)
    traj.mkdir(exist_ok=True)
    pgn_dir = Path(args.pgn_dir) if args.pgn_dir else None
    if pgn_dir:
        pgn_dir.mkdir(parents=True, exist_ok=True)

    learner_cmd = [f"./{binary}", "hash", str(args.hash),
                   "--learn-stream", str(traj),
                   "--total-games", str(args.total_games)]
    if args.tdleaf_out:
        learner_cmd += ["--tdleaf-out", args.tdleaf_out]
    if args.publish:
        learner_cmd += ["--publish", args.publish,
                        "--publish-every", str(args.publish_every)]
        if args.publish_stamped:
            learner_cmd += ["--publish-stamped"]
    if args.delete_consumed:
        learner_cmd += ["--delete"]
    if args.refresh_scores:
        learner_cmd += ["--refresh-scores"]
    if args.lr_scale != 1.0:
        learner_cmd += ["--lr-scale", str(args.lr_scale)]
    if args.sparse_snr > 0:
        learner_cmd += ["--sparse-snr", str(args.sparse_snr)]
    if args.sparse_agree > 0:
        learner_cmd += ["--sparse-agree", str(args.sparse_agree)]
        if args.sparse_agree_min > 0:
            learner_cmd += ["--sparse-agree-min", str(args.sparse_agree_min)]
    if args.sparse_z > 0:
        learner_cmd += ["--sparse-z", str(args.sparse_z)]
    if args.sparse_shrink > 0:
        learner_cmd += ["--sparse-shrink", str(args.sparse_shrink)]
    if args.noise_scale:
        learner_cmd += ["--noise-scale"]
    if args.outcome_r2:
        learner_cmd += ["--outcome-r2"]
    if args.lr_sched:
        learner_cmd += ["--lr-sched"]
    for opt in ("window", "min_windows", "every", "t", "delta", "factor", "floor", "out"):
        v = getattr(args, "lr_sched_" + opt)
        if v is not None:
            learner_cmd += ["--lr-sched-" + opt.replace("_", "-"), str(v)]
    if args.opt_reset:
        learner_cmd += ["--opt-reset"]
    if args.grad_norm:
        learner_cmd += ["--grad-norm"]

    learner_log = open(traj / "learner.log", "a")
    learner = subprocess.Popen(learner_cmd, stdout=learner_log,
                               stderr=learner_log)
    log(f"learner started (pid {learner.pid}) -> {traj}/learner.log")

    actor_env = dict(os.environ)
    actor_env["TDLEAF_FREEZE"] = "1"        # actors never write weights
    actor_env.pop("TDLEAF_DUMP_TSV", None)  # trajectories, not TSV, are the product

    actors = {}      # slot -> (Popen, logfile)
    generation = [0] * args.actors

    def spawn(slot):
        generation[slot] += 1
        seed = args.seed + 1000 * generation[slot]
        cmd = [f"./{binary}", "hash", str(args.hash), "--selfplay",
               "--epd", args.epd,
               *(["--nodes", str(args.nodes)] if args.nodes else []),
               "--epd-shuffle", str(seed),
               "--epd-offset", str(slot), "--epd-stride", str(args.actors),
               # Each actor process draws its OWN perturbation field, so a leg
               # samples a population of slightly different evaluators rather
               # than one global distortion.  Safe per PROCESS but not per
               # game: the score hash caches perturbed evals and outlives a
               # game (clear_hash() is skipped under TDLEAF_FREEZE), so the
               # salt must be fixed for the process -- which it is, since a
               # respawn is a new process with a fresh hash.
               *(["--eval-noise", str(args.eval_noise),
                  "--eval-noise-salt", str(seed + slot)]
                 if args.eval_noise else []),
               # PSQT pattern perturbation: one draw per GENERATION, shared by
               # every actor of that generation (not salted by slot), so the
               # games a learner batch mixes all test the same hypotheses.
               *(["--psqt-noise", str(args.psqt_noise),
                  "--psqt-noise-seed", str((args.seed if args.psqt_noise_seed is None
                                            else args.psqt_noise_seed) + generation[slot]),
                  "--psqt-noise-ref", args.psqt_noise_ref,
                  "--psqt-opponent", args.psqt_opponent,
                  *(["--pair-openings"] if args.pair_openings else [])]
                 if args.psqt_noise > 0 else []),
               "--games", str(args.games_per_actor),
               "--depth", str(args.depth),
               "--traj-out", str(traj)]
        if pgn_dir:
            # One file per actor process: a game is ~5 KB, well past the size
            # an O_APPEND write is atomic at, so actors never share a file.
            cmd += ["--pgn-out",
                    str(pgn_dir / f"actor_{slot}_g{generation[slot]}.pgn"),
                    "--pgn-name", binary.name]
        if not args.adjudicate:
            cmd.append("--no-adjudication")
        lf = open(traj / f"actor_{slot}.log", "a")
        p = subprocess.Popen(cmd, env=actor_env, stdout=lf, stderr=lf)
        actors[slot] = (p, lf)
        log(f"actor {slot} gen {generation[slot]} started (pid {p.pid}, seed {seed})")

    def shutdown(*_):
        log("shutting down")
        for p, lf in actors.values():
            p.terminate()
        if learner.poll() is None:
            (traj / "STOP").touch()
            try:
                learner.wait(timeout=120)
            except subprocess.TimeoutExpired:
                learner.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    for slot in range(args.actors):
        spawn(slot)

    while learner.poll() is None:
        time.sleep(2)
        for slot, (p, lf) in list(actors.items()):
            if p.poll() is not None:
                lf.close()
                if p.returncode != 0:
                    log(f"actor {slot} exited rc={p.returncode} — see log")
                spawn(slot)   # respawn = reload latest published state

    log(f"learner finished (rc={learner.returncode}); stopping actors")
    for p, lf in actors.values():
        p.terminate()
    for p, lf in actors.values():
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
        lf.close()
    learner_log.close()
    log("done")


if __name__ == "__main__":
    main()
