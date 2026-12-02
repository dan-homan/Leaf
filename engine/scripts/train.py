#!/usr/bin/env python3
# Leaf chess engine — training and analysis tooling.
# Copyright (C) 2026 Daniel C. Homan
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.  See the LICENSE file at the root of this repository.
"""
train.py — one command per hybrid-loop iteration:

    promote state -> online self-play generation (TDLeaf learning + leaf/root
    corpus dumping) -> checkpoint -> assemble corpus -> threaded offline
    consolidation -> promote best-epoch net -> gauntlet.

Implements the playbook in the Hybrid_Loop_Runbook note.  Non-interactive;
every phase is skippable, so it also covers the general "start from a given
point and continue learning" cases:

  Full iteration (generate + consolidate + rate; settled gen-3 recipe —
  pure lambda-return: --bt-lambda defaults to 1.0, the --bt-td-lambda
  distance decay (default TDLEAF_LAMBDA = 0.98) supplies all the outcome
  moderation and is the single knob of record):
    python3 train.py --tag iter3 --games 400000 --depth 8 \
        --state tdL10F10x6_ep4.tdleaf.bin --recompile \
        --bt-K 220 --bt-threads 8 \
        --gauntlet-epochs --gauntlet Leaf_vtdL10F10x6-ep4 Leaf_vclassic_eval

  Chained iteration — --continue reads <prev_tag>_final.json and defaults
  --net/--state/--gauntlet-anchors from it, tracks cumulative_games across
  the chain, and auto-adds Leaf_v<prev_tag>-final to the final gauntlet:
    python3 train.py --tag iter4 --continue iter3 --games 1000000 --depth 8 \
        --bt-K 220 --bt-threads 8 --gauntlet-epochs

  --gauntlet-anchors <binary...> is the fixed opponent list that carries
  forward automatically across a --continue chain (e.g. Leaf_vclassic_eval);
  one-off opponents still go in --gauntlet.  --keep-epoch-states keeps every
  epoch's .tdleaf.bin in <tag>_work/train/ (default: only the promoted epoch
  survives).  --keep-work disables all end-of-run pruning inside
  <tag>_work/ for one run (for postmortems on a run that looks suspicious).

  Consolidation is a single process with within-batch thread parallelism
  (--bt-threads, default 8) — synchronous data parallelism, mathematically
  identical to single-threaded training up to float summation order (the
  removed multi-process --bt-sync sharding suffered gradient staleness that
  destroyed the subtle gen-2+ signal; see docs/TRAINING.md).

  Leaf rows (depth 0) default to the same lambda as roots; give them their own
  outcome weight with --bt-leaf-lambda.  Both lambda ceilings are dormant
  scale knobs in the settled recipe (kept to renormalize across corpora with
  different ply-gap distributions, and for reproducing past runs).

  --gauntlet-epochs rates every epoch snapshot vs the net as it stood BEFORE
  offline training as soon as that epoch finishes training (default 1000 games
  at 1+0.01), and prints an epoch ladder table at the end; the best epoch is
  promoted as the final net.  That baseline is the post-online checkpoint when
  this run generated games, or the incoming live state under --skip-online — so
  the ladder always isolates what offline consolidation added, and --gauntlet is
  reserved for opponents of the final promoted net.  The trainer is SIGSTOPped
  while each ladder match runs so training never contends with the games for
  cores, then SIGCONTed to resume.

  Consolidate-only (offline training on existing corpora):
    python3 train.py --tag redo --skip-online \
        --corpus quiet_d8_260702.tsv --corpus quiet_arch_260628d6.tsv \
        --gauntlet Leaf_v260628-2.4e6g

  Generate-only (online games + corpus dump, no offline training):
    python3 train.py --tag gen3 --games 200000 --depth 8 --skip-train

  Start-to-finish from scratch (--init-nnue creates --net + its companion
  .tdleaf.bin, then the same generate -> consolidate -> gauntlet pipeline runs;
  prior = material|classical|noprior, bare flag = material):
    python3 train.py --tag scratch --net nn-scratch.nnue \
        --init-nnue --games 400000 --depth 8 --bt-threads 8 \
        --gauntlet Leaf_vclassic_eval

Run from engine/learn/.  Artifacts land in learn/ and <tag>_work/:
    <netbase>.tdleaf.bin-pre<tag>      backup of the live state (if --state;
                                       deleted on a successful run)
    <netbase>.tdleaf.bin-<tag>-online  post-generation online checkpoint
                                       (deleted on a successful run)
    <tag>_final.nnue                   consolidated net (piece_val baked;
                                       compile rating binaries from this)
    <tag>_final.tdleaf.bin             seeds the next iteration (pairs with
                                       the ORIGINAL base .nnue)
    <tag>_final.json                   run metadata (cumulative games,
                                       gauntlet anchors, epoch-ladder and
                                       final-gauntlet results) — read by
                                       --continue for the next iteration
    Leaf_v<tag>-final                  rating binary (when gauntlet runs);
                                       never resident in run/
    <tag>_work/                        permanent per-run archive, never
                                       deleted on success: corpus.tsv.gz,
                                       the online-generation PGN (gzipped)
                                       and final-gauntlet PGNs, train/
                                       (train.log with the epoch-ladder and
                                       final-gauntlet tables appended, plus
                                       per-epoch .tdleaf.bin if
                                       --keep-epoch-states).  A failed run's
                                       <tag>_work/ is never pruned.
"""

import argparse
import array
import concurrent.futures
import functools
import gzip
import itertools
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import zlib
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ENGINE_DIR = SCRIPT_DIR.parent
LEARN_DIR  = ENGINE_DIR / "learn"
COMP_PL    = "../src/comp.pl"
DEFAULT_NET = "nn-fresh-260628.nnue"


def log(msg):
    print(f"[train {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def die(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def sh(cmd, cwd, env=None, check=True):
    log("$ " + " ".join(str(c) for c in cmd))
    r = subprocess.run([str(c) for c in cmd], cwd=str(cwd), env=env)
    if check and r.returncode != 0:
        die(f"command failed (rc={r.returncode}): {' '.join(str(c) for c in cmd)}")
    return r.returncode


def open_corpus(path):
    """Open a corpus TSV for reading, transparently handling .gz (archived
    <tag>_work/corpus.tsv.gz files are gzipped; live dumps are not)."""
    return (gzip.open(path, "rt", errors="replace") if str(path).endswith(".gz")
            else open(path, errors="replace"))


# --bt-rows -> index into the (total, root, leaf) count triple.
ROW_KIND = {"both": 0, "root": 1, "leaf": 2}

# |cp| cap on training rows.  The dump applied it until 2026-09-28; root rows
# are now dumped ungated (every root, with a `pv` column), so the cap moved
# here.  Older dumps never hold a row beyond it, so their counts are unchanged.
CORPUS_MAX_CP = 1500


def pv_quiet(pv, k):
    """True if the root dump's `pv` column shows no capture, check or
    promotion in its first K plies (tdleaf_format_pv tokens:
    <from><to>[promo][x<captured>][+][c][e])."""
    if pv == "-":
        return True
    for t in pv.split()[:k]:
        if t == "...":
            break
        body = t[4:]
        if "x" in body or "+" in body or body[:1] in ("n", "b", "r", "q"):
            return False
    return True


def row_quiet(col, quiet):
    """The training-row filter, shared by counting and assembly so a budget
    always means "rows actually trained on".  QUIET = (gate_cp, pv_k, pv_cap):

    * |cp| > CORPUS_MAX_CP never trains.
    * PV mode (pv_k > 0) on a row that carries a `pv` column (root rows dumped
      since 2026-09-28): quiet iff no capture/check/promotion in the first
      pv_k PV plies, optionally also |cp - gate| <= pv_cap.  No residual gate --
      the 4.5e6g arms found the residual gate rejects valuable quiet rows
      (P1 +33.2 vs G60 +8.3 at depth 8, docs/Learning_Investigation.md).
      Rows that also carry `leaf_ok` (dumped since 2026-10-02) must have it
      set: the PV judged must be the line the score came from.  ~3% of rows
      fail it -- mostly short draw lines in endgames, which the PV test
      would otherwise pass by default -- and dropping them was Elo-neutral
      on 3e6g (-0.7 +- 5 at depth 8), so this is for correctness.
    * Otherwise (no `pv` column: older dumps, leaf rows) the residual gate
      |cp - gate| <= gate_cp, as before.  Rows with no `gate` column either
      (dumped before 2026-09-03) were gated at dump time and pass through."""
    gate_cp, pv_k, pv_cap = quiet
    cp = int(col[1])
    if abs(cp) > CORPUS_MAX_CP:
        return False
    if pv_k > 0 and len(col) >= 9:
        if len(col) >= 10 and col[9] != "1":
            return False
        if pv_cap > 0 and abs(cp - int(col[7])) > pv_cap:
            return False
        return pv_quiet(col[8], pv_k)
    if gate_cp > 0 and len(col) >= 8:
        return abs(cp - int(col[7])) <= gate_cp
    return True


def quiet_suffix(quiet):
    """Row-count cache suffix naming the filter, so each rule keeps its own
    cache and the legacy <path>.rows.g<cp> files stay valid."""
    gate_cp, pv_k, pv_cap = quiet
    s = f".g{gate_cp}" if gate_cp > 0 else ""
    if pv_k > 0:
        s += f".pv{pv_k}" + (f".c{pv_cap}" if pv_cap > 0 else "")
    return s


def corpus_row_counts(path, quiet=(0, 0, 0)):
    """(total, root, leaf) data rows, cached alongside the corpus as
    <path>.rows.  Counting a multi-GB .gz costs a full decompress and the
    window re-reads the same archives every iteration, so it is paid once.
    A one-field cache from before the root/leaf split is ignored and rewritten.

    Only rows passing row_quiet(QUIET) are counted, so a budget built from
    these numbers means "rows actually trained on".  Each filter gets its own
    cache file (quiet_suffix) so the unfiltered <path>.rows stays valid."""
    cache = Path(str(path) + ".rows" + quiet_suffix(quiet))
    if cache.is_file():
        parts = cache.read_text().split()
        if len(parts) >= 3:
            try:
                return tuple(int(x) for x in parts[:3])
            except ValueError:
                pass
    total = root = leaf = 0
    with open_corpus(path) as f:
        for line in f:
            if line.startswith("#") or line.startswith("fen\t"):
                continue
            col = line.rstrip("\n").split("\t")
            if len(col) < 5 or not row_quiet(col, quiet):
                continue
            total += 1
            if col[4] == "0":
                leaf += 1
            else:
                root += 1
    try:
        cache.write_text(f"{total} {root} {leaf}\n")
    except OSError:
        pass
    return total, root, leaf


def final_anchor_elo(tag, anchors):
    """Elo of <tag>'s promoted net against the first gauntlet anchor it shares
    with ANCHORS (falling back to its first final-gauntlet entry), or None.

    Prefer `tc_anchor_gauntlet` when the leg recorded one: this number labels a
    corpus's generator across the whole chain window, and a fixed-depth
    gauntlet reports a compressed, depth-dependent scale that cannot be read
    against a leg rated at the TC.  The continuity leg exists precisely so one
    scale survives.  (Metadata only — it does not drive the corpus quotas.)"""
    if not tag:
        return None
    p = LEARN_DIR / f"{tag}_final.json"
    if not p.is_file():
        return None
    try:
        with open(p) as f:
            j = json.load(f)
        fg = j.get("tc_anchor_gauntlet") or j.get("final_gauntlet") or []
    except (OSError, ValueError):
        return None
    for a in anchors or []:
        for e in fg:
            if e.get("opponent") == a:
                return e.get("elo")
    return fg[0].get("elo") if fg else None


def chain_corpus_files(work):
    """The files to window on for one archived iteration, newest form first.

    Prefer that iteration's RAW DUMPS over its assembled corpus.tsv.gz.  From
    2026-09-06 the dumps are kept, and they are the right thing to window on:
    they hold only THAT leg's own games, at the full dump gate, both row types.
    corpus.tsv.gz is the assembled WINDOW — for any leg from m260720-6e6g on it
    already contains four older corpora, so windowing on it double-counts them.
    Concretely, `--continue m260720-6e6g --corpus-window 4` would have drawn
    5.5e6g, 5e6g and 4.5e6g both directly AND inside 6e6g's assembly: dedup
    removes the duplicate rows but the Bresenham quotas are computed before
    dedup, so the budget under-delivers, and the re-weighting cuts the game
    diversity that A1 measured as worth ~45 Elo.

    Legs predating the keep-dumps change have no raw dumps and fall back to
    corpus.tsv.gz, which for those legs IS their own dump (the corpus-window
    feature postdates them)."""
    dumps = sorted(work.glob("*.root.tsv.gz")) + sorted(work.glob("*.leaf.tsv.gz"))
    if not dumps:
        dumps = sorted(work.glob("*.root.tsv")) + sorted(work.glob("*.leaf.tsv"))
    if dumps:
        return dumps
    corpus = work / "corpus.tsv.gz"
    return [corpus] if corpus.is_file() else []


def chain_corpora(continue_tag, window, anchors):
    """Walk parent_tag back from CONTINUE_TAG and return up to WINDOW entries
    (tag, [corpus_files], generator_elo) for chain iterations that still have an
    archived corpus.  See chain_corpus_files for which files, and why.

    A corpus is labelled by its GENERATOR — the net that played those games,
    which is that iteration's PARENT's promoted net, not its own.  (Getting
    this backwards is what made the A1 arm silently include a corpus 75 Elo
    staler than the rest; see docs/history/Offline_Learning_Investigation.md 2.1.)"""
    out, tag, seen = [], continue_tag, set()
    while tag and len(out) < window and tag not in seen:
        seen.add(tag)
        parent, mode = None, None
        sc = LEARN_DIR / f"{tag}_final.json"
        if sc.is_file():
            try:
                with open(sc) as f:
                    j = json.load(f)
                parent, mode = j.get("parent_tag"), j.get("gen_mode")
            except (OSError, ValueError):
                parent = None
        # A consolidation step played no games: its work dir holds only the
        # assembled window corpus.tsv.gz, which is older legs' rows again.
        # Walk through it to its parent without counting it against WINDOW.
        if mode == "consolidation":
            tag = parent
            continue
        files = chain_corpus_files(LEARN_DIR / f"{tag}_work")
        if files:
            out.append((tag, files, final_anchor_elo(parent, anchors)))
        tag = parent
    return out


def share_quotas(sizes, total, mode="source"):
    """Split TOTAL rows across sources, capped at each source's own size,
    redistributing whatever a small source cannot take.

    mode="source": as evenly as possible — every ITERATION contributes equally.
    mode="game":   proportional to available rows — every GAME contributes
                   equally, since rows-per-game is near-constant across legs.

    Which to want is a real trade, not an oversight.  Even-per-source protects
    the multi-generation mixture when one leg dwarfs the others (a single
    2M-game leg would take ~83% of the budget under "game", losing the diversity
    A1 measured at +45 Elo); proportional stops a SMALL, older leg from
    outweighing a large fresh one per game, which matters because corpus labels
    distil their generator (7.3).

    Note what the choice does NOT affect: the number of distinct games.  The
    Bresenham sampler in write_corpus spreads within each source, so any quota
    above ~1 row/game touches every game either way — m260720-6e6g's sidecar
    records corpus_games = 2,499,993 for a 5 x 500k window.  What it controls is
    rows PER game, i.e. how much weight each generator vintage carries."""
    quota = [0] * len(sizes)
    active = [i for i in range(len(sizes)) if sizes[i] > 0]
    remaining = min(total, sum(sizes))
    if mode == "game":
        pool = sum(sizes)
        if pool > 0:
            for i in active:
                quota[i] = min(sizes[i], remaining * sizes[i] // pool)
            remaining -= sum(quota)
            # hand the rounding remainder to whoever still has room
            for i in active:
                if remaining <= 0:
                    break
                take = min(remaining, sizes[i] - quota[i])
                quota[i] += take
                remaining -= take
        return quota
    while active and remaining > 0:
        share = max(1, remaining // len(active))
        for i in list(active):
            take = min(share, sizes[i] - quota[i], remaining)
            quota[i] += take
            remaining -= take
            if quota[i] >= sizes[i]:
                active.remove(i)
            if remaining == 0:
                break
    return quota


def write_corpus(corpus_path, sources, sizes, quota, game_ply_axis, row_kind=0,
                 quiet=(0, 0, 0)):
    """Sample, renumber and dedup SOURCES into CORPUS_PATH.

    SOURCES is [(label, [files], generator_elo)] and QUOTA[i] rows are taken
    from SOURCES[i] (which holds SIZES[i] rows), spread evenly by a Bresenham
    accumulator so every game contributes rather than taking a prefix of the
    shards.

    Two things happen per row beyond the sampling:

    * **gid renumbering, per source.**  Raw dump gids are (pid & 0xFFF) << 20
      plus a counter (tdleaf.cpp), so the same gid recurs across iterations;
      concatenating corpora unchanged would fuse two unrelated games into one
      endply / validation-split unit.
    * **Dedup**, unconditional.  Duplicate rows (identical in every field but
      gid) come from replayed games — worst case a frozen deterministic pair,
      one unique game per opening — and straddle the trainer's by-game split,
      both overfitting and leaking validation.  Keys are 8-byte blake2b of the
      gid-stripped row; a truncation collision costs one falsely-dropped row
      with probability ~5e-4 per 134M-row corpus.  Dedup runs AFTER sampling.
      Memory: keys go into a flat uint64 array (8 B/row) and duplicates are
      found afterwards with one numpy sort (another 8 B/row), then removed in
      a rewrite pass that keeps each key's FIRST occurrence and renumbers gids
      in first-kept-row order -- byte-identical to the old in-loop Python set,
      which cost ~80 B/row and OOM-killed a 382M-row window at 26 GB.  With no
      duplicates (the usual case) the rewrite is skipped.

    Returns (rows_written, distinct_games, duplicates_dropped, rows_per_source).
    """
    rows = dropped = gid_next = 0
    keys = array.array("Q")      # one 8-byte dedup key per written row
    per_source = []
    with open(corpus_path, "w") as out:
        if game_ply_axis:
            out.write("# tdleaf-corpus axis=game-ply\n")
        for (_tag, files, _elo), size, want in zip(sources, sizes, quota):
            if want <= 0 or size <= 0:
                per_source.append(0)
                continue
            gmap = {}
            acc = 0
            taken = 0
            for src in files:
                with open_corpus(src) as f:
                    for line in f:
                        if line.startswith("#") or line.startswith("fen\t"):
                            continue
                        p = line.rstrip("\n").split("\t")
                        if len(p) < 6:
                            continue
                        # Row-type filter FIRST, so the Bresenham accumulator
                        # counts only eligible rows and `want` means "rows
                        # actually trained on".  Filtering after sampling would
                        # silently deliver a fraction of the requested budget.
                        if row_kind == 1 and p[4] == "0":
                            continue
                        if row_kind == 2 and p[4] != "0":
                            continue
                        # Quiet filter, for the same reason and at the same
                        # point: the dump is wide (root rows ungated, with
                        # `gate` and `pv`), so what actually trains is chosen
                        # HERE (row_quiet).
                        if not row_quiet(p, quiet):
                            continue
                        acc += want
                        if acc < size:
                            continue
                        acc -= size
                        # The training corpus carries the first 8 columns;
                        # the root dump's `pv` / `leaf_ok` (9, 10) stay in
                        # the raw dump.
                        p = p[:8]
                        # fen cp result ply depth gid endply — drop gid (5)
                        keys.append(int.from_bytes(hashlib.blake2b(
                            "\t".join(p[:5] + p[6:]).encode(),
                            digest_size=8).digest(), "little"))
                        g = gmap.get(p[5])
                        if g is None:
                            g = gid_next
                            gmap[p[5]] = g
                            gid_next += 1
                        p[5] = str(g)
                        out.write("\t".join(p) + "\n")
                        rows += 1
                        taken += 1
            per_source.append(taken)

    # ---- dedup: find repeated keys, drop all but the first occurrence ------
    import numpy as np
    k = np.frombuffer(keys, dtype=np.uint64)
    srt = np.sort(k)
    rep = srt[1:][srt[1:] == srt[:-1]]
    del srt
    if rep.size == 0:
        return rows, gid_next, dropped, per_source
    dup_vals = set(np.unique(rep).tolist())
    del rep
    bounds = list(itertools.accumulate(per_source))      # row-index ends per source
    tmp = Path(str(corpus_path) + ".dedup")
    seen_dup = set()
    gmap = {}
    gid_next = rows = 0
    per_source = [0] * len(bounds)
    src_i = 0
    i = 0
    with open(corpus_path) as fin, open(tmp, "w") as fout:
        for line in fin:
            if line.startswith("#"):
                fout.write(line)
                continue
            while src_i < len(bounds) - 1 and i >= bounds[src_i]:
                src_i += 1
            kv = int(k[i]); i += 1
            if kv in dup_vals:
                if kv in seen_dup:
                    dropped += 1
                    continue
                seen_dup.add(kv)
            p = line.rstrip("\n").split("\t")
            g = gmap.get(p[5])
            if g is None:
                g = gid_next
                gmap[p[5]] = g
                gid_next += 1
            p[5] = str(g)
            fout.write("\t".join(p) + "\n")
            rows += 1
            per_source[src_i] += 1
    os.replace(tmp, corpus_path)
    return rows, gid_next, dropped, per_source


def root_row_trainable(col, pv_k):
    """The label-INDEPENDENT part of row_quiet() in PV mode: the `pv` test and
    `leaf_ok`.  Safe to apply before re-labelling (the |cp| cap, which depends on
    the label, is applied at assembly on the new label).  Rows without a `pv`
    column pass -- the residual gate decides them at assembly."""
    if len(col) >= 10 and col[9] != "1":
        return False
    if len(col) >= 9:
        return pv_quiet(col[8], pv_k)
    return True


def _split_rows(files, root_out, leaf_out, keep_root=None):
    """Stream SOURCE files into separate root/leaf files, preserving order.

    Handles both shapes a source can take: the raw dumps, already separate
    (<tag>.<pid>.root.tsv[.gz] and .leaf.tsv[.gz]), and a single assembled
    corpus.tsv.gz holding both types interleaved by block.  KEEP_ROOT, if
    given, is a predicate on a root row's columns; rows failing it are not
    written (they would be dropped at assembly anyway).  Returns
    (n_root, n_leaf, game_ply_axis)."""
    nr = nl = 0
    axis = False
    with open(root_out, "w") as ro, open(leaf_out, "w") as lo:
        for f in files:
            with open_corpus(f) as fh:
                for line in fh:
                    if line.startswith("#"):
                        if "axis=game-ply" in line:
                            axis = True
                        continue
                    if line.startswith("fen\t"):
                        continue
                    col = line.split("\t", 6)
                    if len(col) < 6:
                        continue
                    if col[4] == "0":
                        lo.write(line); nl += 1
                    elif keep_root is None or \
                            keep_root(line.rstrip("\n").split("\t")):
                        ro.write(line); nr += 1
    return nr, nl, axis


def _merge_join(root_in, leaf_in, pairs_root, pairs_leaf):
    """Line-align each root row with its PV leaf on (gid, ply).

    Both rows of a record are written from one TDRecord in one loop in
    tdleaf.cpp with identical dump_gid and game_ply, and within a source the two
    streams are in the same (gid, ply) order — so this is a streaming merge, no
    hash table and no sort.  The quiet gates are what break pairing: root is
    gated on |root_static - root_search| and leaf on |leaf_static - propagated
    root search|, different quantities, so they accept different records.  At
    the wide dump gate ~99% pair; at a 60 cp dump ~81%.  Returns the pair count."""
    n = 0
    with open(root_in) as rf, open(leaf_in) as lf, \
         open(pairs_root, "w") as ro, open(pairs_leaf, "w") as lo:
        ln = lf.readline()
        lc = ln.split("\t") if ln else None
        for rline in rf:
            rc = rline.split("\t")
            while lc and (int(lc[5]) < int(rc[5]) or
                          (int(lc[5]) == int(rc[5]) and int(lc[3]) < int(rc[3]))):
                ln = lf.readline()
                lc = ln.split("\t") if ln else None
            if lc and int(lc[5]) == int(rc[5]) and int(lc[3]) == int(rc[3]):
                ro.write(rline); lo.write(ln); n += 1
                ln = lf.readline()
                lc = ln.split("\t") if ln else None
    return n


def retarget_source(label, files, rt_dir, frac, keep_root=None, threads=8):
    """Rebuild a source's root rows with labels taken from their PV leaf,
    re-evaluated on the CURRENT weights (D. Homan's retargeting proposal).

    The stored root label is the generator's search score, which goes stale as
    the net moves past the generator.  The PV leaf sits ~8 ply down, so
    eval_now(leaf) - eval_now(root) still carries the search's verdict: this is
    not a degenerate self-target.  FRAC blends, cp' = (1-f)*cp + f*eval_now(leaf);
    f = 1 is the full retarget measured in Online_Learning_Investigation.md 7.7.

    Runs BEFORE corpus assembly and writes a real root-row file, so the quotas,
    dedup and gid renumbering downstream are untouched — and, unlike a
    post-assembly filter, the row budget cannot silently under-deliver.

    Returns the retargeted file, or None if the source has no leaf rows to pair
    against (a root-only archive)."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", label)
    root_in  = rt_dir / f"{safe}.root.tsv"
    leaf_in  = rt_dir / f"{safe}.leaf.tsv"
    nr, nl, axis = _split_rows(files, root_in, leaf_in, keep_root)
    if nr == 0 or nl == 0:
        root_in.unlink(missing_ok=True); leaf_in.unlink(missing_ok=True)
        return None
    pr = rt_dir / f"{safe}.pairs_root.tsv"
    pl = rt_dir / f"{safe}.pairs_leaf.tsv"
    npair = _merge_join(root_in, leaf_in, pr, pl)
    root_in.unlink(missing_ok=True); leaf_in.unlink(missing_ok=True)
    if npair == 0:
        return None
    log(f"  retarget {label}: {npair:,} of {nr:,} root rows paired "
        f"({100.0 * npair / nr:.1f}%)")

    cp_out = rt_dir / f"{safe}.leaf_cp.txt"
    sh(["./Leaf_vbt", "--batch-train", str(pl.resolve()),
        "--bt-rescore", str(cp_out.resolve()),
        "--bt-threads", threads, "--bt-max", npair + 1000], cwd=rt_dir)
    with open(cp_out) as f:
        ncp = sum(1 for _ in f)
    if ncp != npair:
        die(f"retarget {label}: rescore returned {ncp} rows for {npair} pairs — "
            f"line alignment broken, refusing to build a scrambled corpus")

    out = rt_dir / f"{safe}.retargeted.tsv"
    with open(pr) as rf, open(cp_out) as cf, open(out, "w") as of:
        if axis:
            of.write("# tdleaf-corpus axis=game-ply\n")
        for rline, cline in zip(rf, cf):
            col = rline.rstrip("\n").split("\t")
            new = int(cline)
            col[1] = str(new if frac >= 1.0
                         else int(round((1.0 - frac) * int(col[1]) + frac * new)))
            of.write("\t".join(col) + "\n")
    for p in (pr, pl, cp_out):
        p.unlink(missing_ok=True)
    return out


def _corpus_is_game_ply(path):
    """True if a corpus TSV carries the '# tdleaf-corpus axis=game-ply' marker
    (Phase C dumps, ply column = game-ply).  Absence means legacy record-index
    axis.  Only the leading comment/header block is scanned, so this is cheap
    even on multi-GB dumps."""
    with open_corpus(path) as f:
        for line in f:
            if line.startswith("#"):
                if "axis=game-ply" in line:
                    return True
                continue
            if line.startswith("fen\t"):
                continue
            break
    return False


def binary_baked_net_matches(binary, net_name):
    """True if BINARY was compiled with NNUE_NET=net_name.  The default net
    path is embedded as a literal string, so a stale binary built for a
    different net (common when the Leaf_v<version> name is reused across runs
    with different --net) is detected by a simple string search."""
    try:
        blob = binary.read_bytes()
    except OSError:
        return False
    return net_name.encode() in blob


def compile_binary(version, net_name, tdleaf, force=False):
    """Compile Leaf_v<version> in learn/, where it will run; returns its path.

    comp.pl compiles into the current directory, so building here means no copy
    step and nothing transiting run/.  run/ is for durable engines only, and
    nothing may execute with run/ as its cwd (main_bk.dat would feed it book
    moves) -- see docs/TRAINING.md, "The run/ invariant"."""
    binary = LEARN_DIR / f"Leaf_v{version}"
    if binary.exists() and not force:
        if binary_baked_net_matches(binary, net_name):
            log(f"using existing binary {binary.name}")
            return binary
        # The name was reused for a different net — reusing it would load the
        # wrong (or a missing) .nnue at runtime.  Recompile against net_name.
        log(f"{binary.name} was built for a different net — recompiling "
            f"against {net_name}")
    flags = ["NNUE=1", f"NNUE_NET={net_name}"]
    if tdleaf:
        flags.append("TDLEAF=1")
    sh(["perl", COMP_PL, version] + flags + ["OVERWRITE"], cwd=LEARN_DIR)
    if not binary.exists():
        die(f"compile did not produce {binary}")
    return binary


def tdleaf_content_hash(path):
    """Return the v10+ source-.nnue content hash stored in a .tdleaf.bin,
    or None for pre-v10 files / unreadable headers."""
    try:
        with open(path, "rb") as f:
            hdr = f.read(12)
        magic = int.from_bytes(hdr[0:4], "little")
        version = int.from_bytes(hdr[4:8], "little")
        if magic != 0x544D4C46 or version < 10:
            return None
        return int.from_bytes(hdr[8:12], "little")
    except OSError:
        return None


def piece_value_canary(binary, cwd, label):
    """Drift canary for pure-PSQT: run BINARY (which loads its .nnue + .tdleaf.bin
    companion) and log the extracted PSQT piece values.  Warns loudly if the
    extracted pawn value leaves [85, 130] cp — the pure-PSQT material scale is
    only loss-anchored, so slow drift is expected but a large excursion signals
    the outcome-imbalance pathology (see docs/TRAINING.md).  Report-only under
    NNUE_FIXED_PIECE_VALUES; never constrains training."""
    try:
        # netinfo prints the piece-value banner on demand (startup went silent
        # when the unconditional load dump was removed).
        out = subprocess.run([f"./{binary}"], cwd=str(cwd), input="netinfo\nquit\n",
                             capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError) as e:
        log(f"piece-value canary ({label}): could not run {binary}: {e}")
        return
    m = re.search(r"piece values from PSQT[^:]*: "
                  r"P=(-?\d+) N=(-?\d+) B=(-?\d+) R=(-?\d+) Q=(-?\d+) cp", out)
    if not m:
        log(f"piece-value canary ({label}): banner not found")
        return
    p, n, b, r, q = (int(x) for x in m.groups())
    log(f"piece-value canary ({label}): P={p} N={n} B={b} R={r} Q={q} cp")
    if not (85 <= p <= 130):
        log(f"  *** WARNING: extracted pawn {p} cp is outside [85, 130] — "
            f"possible material-scale drift; investigate before trusting this net ***")


def pgn_score(pgn_path, name_substr):
    """W/L/D and Elo for the engine whose name contains name_substr.

    The error is the **PENTANOMIAL one sigma**.  match.py plays each opening
    twice with colours reversed and `[Round]` is the pair key, so games arrive
    in correlated pairs; the per-game binomial variance this used to assume is
    simply the wrong model for that design.  Pairing cuts the variance, so the
    old figure ran ~10% conservative (1000-game sample: 11.72 binomial against
    10.74 pentanomial).

    ⚠️ **UNITS.**  This returns ONE SIGMA.  fastchess's own `Elo: x +/- y` line
    is a **95% confidence interval** over the same pentanomial model — 1.96x
    this number, verified to 0.01 Elo on three separate 1000-game matches.  The
    two must never be mixed in one table: doing so is what made a set of
    Part 7 arms look far less significant than they were, and made the chain
    history look more precise than it was by comparison.
    """
    W = L = D = 0
    rounds = {}
    text = Path(pgn_path).read_text(errors="replace")
    for rnd, w, b, r in re.findall(
            r'\[Round "([^"]+)"\][\s\S]*?\[White "([^"]+)"\]\s*'
            r'\[Black "([^"]+)"\]\s*\[Result "([^"]+)"\]', text):
        is_white = name_substr in w
        if r == "1/2-1/2":
            pt = 0.5; D += 1
        elif (r == "1-0") == is_white:
            pt = 1.0; W += 1
        elif r in ("1-0", "0-1"):
            pt = 0.0; L += 1
        else:
            continue
        rounds.setdefault(rnd, []).append(pt)
    n = W + L + D
    if n == 0:
        return 0, 0, 0, float("nan"), float("nan")
    s = (W + 0.5 * D) / n
    if not 0 < s < 1:
        return W, L, D, (float("inf") if s == 1 else float("-inf")), float("nan")
    elo = -400 * math.log10(1 / s - 1)

    pairs = [sum(v) for v in rounds.values() if len(v) == 2]
    if len(pairs) > 1 and 2 * len(pairs) >= 0.9 * n:
        # Pentanomial: variance of the PAIR score, over pairs.
        m = sum(pairs) / len(pairs)
        var = sum((x - m) ** 2 for x in pairs) / (len(pairs) - 1)
        se_s = math.sqrt(var / len(pairs)) / 2.0
    else:
        # Unpaired (or mostly unpaired) PGN: trinomial per-game variance.  Still
        # correct for W/D/L outcomes, unlike the binomial s(1-s) it replaces.
        ex2 = (W * 1.0 + D * 0.25) / n
        se_s = math.sqrt(max(ex2 - s * s, 0.0) / n)
    err = 400 / math.log(10) * se_s / (s * (1 - s))
    return W, L, D, elo, err


def render_epoch_ladder(tag, opp, games, budget, results):
    """Format the epoch-ladder results table as printable lines (used for
    both stdout and the persisted train.log).  BUDGET is the rating condition
    — a depth or a TC — without which the Elo column cannot be read."""
    lines = [f"=== Epoch ladder: {tag} vs {opp} "
             f"({games} games at {budget}) ==="]
    for ep, (W, L, D, elo, err) in results:
        n = W + L + D
        s = 100 * (W + 0.5 * D) / max(n, 1)
        lines.append(f"  epoch {ep}:  W/L/D {W}/{L}/{D}  score {s:5.1f}%  "
                     f"Elo {elo:+.0f} ± {err:.0f}")
    return lines


def budget_args(depth, tc):
    """match.py arguments for one rating budget: fixed depth if DEPTH is set
    (match.py then selects `-tc inf` itself), otherwise the time control."""
    return ["--depth", depth] if depth else ["-tc", tc]


def budget_label(depth, tc):
    """How a rating budget reads in a log line / results table."""
    return f"depth {depth}" if depth else tc


def render_gauntlet(label, results, budget=None, kind="Gauntlet"):
    """Format a results table (stdout + train.log).  BUDGET is the rating
    condition — a depth or a TC — and belongs in the header, because an Elo
    is only comparable against another measured the same way."""
    head = f"=== {kind} results: {label}"
    lines = [head + (f"  [{budget}] ===" if budget else " ===")]
    for opp, (W, L, D, elo, err) in results:
        n = W + L + D
        s = 100 * (W + 0.5 * D) / max(n, 1)
        lines.append(f"  vs {opp:<28} n={n:<5} W/L/D {W}/{L}/{D}  "
                     f"score {s:5.1f}%  Elo {elo:+.0f} ± {err:.0f}")
    return lines


def gzip_and_remove(path):
    """Gzip PATH to PATH.gz in place and remove the original."""
    with open(path, "rb") as fin, gzip.open(f"{path}.gz", "wb") as fout:
        shutil.copyfileobj(fin, fout)
    path.unlink()


def concat_gzip(paths, out):
    """Stream PATHS into one gzip at OUT, then remove the originals."""
    with gzip.open(out, "wb") as fout:
        for p in paths:
            with open(p, "rb") as fin:
                shutil.copyfileobj(fin, fout)
    for p in paths:
        p.unlink()


def prune_work_dir(work, tdir, epoch_bin_dir, tag, pick_ep, keep_epoch_states):
    """End-of-run pruning inside <tag>_work/ on a successful run.  The work
    dir itself is never deleted — it's the permanent per-run archive — but
    genuinely single-use/regenerable contents are pruned: epoch-ladder PGNs
    (their Elo is already captured in the log/sidecar), non-winning epoch
    .nnue files (regenerable via Leaf_vbt --write-nnue), and per-epoch
    .tdleaf.bin unless --keep-epoch-states.  corpus.tsv, the online-generation
    PGN and the raw per-shard dumps are gzip'd in place, not deleted.  The
    per-actor generation PGNs are concatenated into one <tag>_gen.pgn.gz and
    kept — they are the only complete record of the games played (the corpus
    is gated, the .tdg stream is consumed), so they are never pruned away.

    The raw dumps used to be deleted here as "superseded by corpus.tsv.gz".
    They are not: the assembled corpus holds the row type --bt-rows selected
    (root, by default) at the width --bt-quiet-cp cut, while the raw dumps hold
    BOTH row types at the full dump gate.  Deleting them threw away every
    (root, leaf) pair and every row outside the training cut — which is exactly
    what made 6e6g's leaf rows unrecoverable and forced the retargeting
    experiment to reconstruct pairs from five older archives instead
    (Online_Learning_Investigation.md 7.7.1).  Roughly +5 GB per leg, against a
    corpus that cannot be regenerated without replaying the games."""
    for dump in work.glob(f"{tag}.*.tsv"):
        gzip_and_remove(dump)

    # Retarget intermediates: fully regenerable from the dumps plus the seed
    # state, and ~15 GB for a 190M-row window.  The retargeted corpus itself is
    # already folded into corpus.tsv.gz.
    rt_dir = work / "retarget"
    if rt_dir.is_dir():
        for p in rt_dir.iterdir():
            p.unlink()
        try:
            rt_dir.rmdir()
        except OSError:
            pass

    corpus = work / "corpus.tsv"
    if corpus.is_file():
        gzip_and_remove(corpus)

    # Generation PGNs: one file per actor generation becomes one archive.  At
    # ~4.8 KB/game this is ~1.4 GB raw / ~420 MB gzip'd per 300k-game iteration.
    pgn_dir = work / "pgn"
    if pgn_dir.is_dir():
        # Chronological, not lexicographic: generation first (it is the weight
        # epoch), then slot -- so the archive reads in the order the run played.
        def _order(p):
            m = re.match(r"actor_(\d+)_g(\d+)\.pgn$", p.name)
            return (int(m.group(2)), int(m.group(1))) if m else (0, 0)
        parts = sorted(pgn_dir.glob("actor_*.pgn"), key=_order)
        if parts:
            concat_gzip(parts, work / f"{tag}_gen.pgn.gz")
        try:
            pgn_dir.rmdir()
        except OSError:
            pass

    for pgn in work.glob(f"match_{tag}_d*.pgn"):
        gzip_and_remove(pgn)

    for pgn in work.glob(f"match_{tag}-ep*_vs_*.pgn"):
        pgn.unlink()

    if tdir.is_dir():
        for nnue in tdir.glob(f"{tag}_ep*.nnue"):
            if nnue.name != f"{tag}_ep{pick_ep}.nnue":
                nnue.unlink()
        if not keep_epoch_states:
            for td in tdir.glob(f"{tag}_ep*.tdleaf.bin"):
                td.unlink()

    # Epoch rating binaries are deleted right after each match already —
    # sweep any leftovers defensively (e.g. a ladder that was interrupted).
    if epoch_bin_dir.is_dir():
        for p in epoch_bin_dir.iterdir():
            p.unlink()
        try:
            epoch_bin_dir.rmdir()
        except OSError:
            pass


def inherited_lr_scale(tag):
    """The online rate a --lr-sched leg should start at: the rate the nearest
    ancestor that GENERATED games ended at (its lr_scale_end, or its fixed
    lr_scale if it ran unscheduled), walking past consolidation and skip-online
    steps.  None if nothing on the chain records one."""
    seen = set()
    while tag and tag not in seen:
        seen.add(tag)
        sc = LEARN_DIR / f"{tag}_final.json"
        if not sc.is_file():
            return None
        with open(sc) as f:
            j = json.load(f)
        if j.get("gen_mode") in ("consolidation", "skip-online"):
            tag = j.get("parent_tag")
            continue
        if j.get("lr_scale_end") is not None:
            return float(j["lr_scale_end"]), f"{tag} lr_scale_end"
        if j.get("lr_scale") is not None:
            return float(j["lr_scale"]), f"{tag} lr_scale"
        return None
    return None


def main():
    ap = argparse.ArgumentParser(
        description="One hybrid-loop iteration: generate -> consolidate -> gauntlet.")
    ap.add_argument("--tag", required=True,
                    help="Iteration name (prefixes all artifacts)")
    ap.add_argument("--net", default=None,
                    help=f"Base .nnue in learn/ (default: {DEFAULT_NET}, or "
                         "the net recorded in --continue's sidecar)")
    ap.add_argument("--continue", dest="continue_tag", default=None, metavar="PREV_TAG",
                    help="Chain from a prior run: read learn/PREV_TAG_final.json "
                         "and default --net/--state/--gauntlet-anchors from it, "
                         "track cumulative_games across the chain, and "
                         "auto-add Leaf_v<PREV_TAG>-final to the final gauntlet")
    ap.add_argument("--init-nnue", nargs="?", const="material", default=None,
                    choices=["material", "classical", "noprior"],
                    help="Initialise a fresh --net (and its companion .tdleaf.bin) "
                         "before generating — turns this into a start-to-finish run. "
                         "'material' (bare flag default) = classical material-only "
                         "PSQT prior; 'classical' = material + phase-interpolated "
                         "piece-square tables; 'noprior' = uniform 100 cp PSQT "
                         "(materially blind). Fails if --net already exists.")
    ap.add_argument("--state", default=None,
                    help="Promote this .tdleaf.bin to the live training state "
                         "before generating (default: keep the live state)")
    # online generation
    ap.add_argument("--skip-online", action="store_true",
                    help="Skip generation; train on --corpus files only")
    ap.add_argument("--games", type=int, default=400000)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--nodes", type=int, default=0,
                    help="Node budget per move for generation (0 = fixed depth). "
                         "--depth becomes a ceiling; see selfplay_run.py --nodes")
    ap.add_argument("--eval-noise", type=int, default=0, metavar="CP",
                    help="Positional-uncertainty perturbation during generation "
                         "(0 = off, the default).  Zero-mean offset of sd CP cp "
                         "on the static eval, keyed on the PAWN STRUCTURE alone "
                         "so it is constant across every non-pawn move: it "
                         "changes which pawn structure the engine steers "
                         "toward, not its tactics.  Each actor draws its own "
                         "field.  Free below ~10cp (measured 0 +/- 10 Elo at "
                         "sigma 10), costly above (-17 at 15, -45 at 30, -66 at "
                         "40).  TDLeaf gradients are unaffected -- the learner "
                         "never calls score_pos and --refresh-scores re-derives "
                         "labels on clean weights.  It is a POSITION-DIVERSITY "
                         "knob: at sigma 5 every game diverges by ply 1, but "
                         "draw rate and quiet fraction are unchanged, so it is "
                         "not a remedy for the sharpness drift (see "
                         "docs/Learning_Investigation.md).")
    ap.add_argument("--psqt-noise", type=float, default=0.0, metavar="FRAC",
                    help="PSQT hypothesis play for the ACTORS (0 = off, the "
                         "default): the POSITIONAL part of each (piece type, "
                         "PSQT bucket) group of PSQT entries is scaled by "
                         "(1+eps), eps ~ N(0, FRAC), material untouched; one "
                         "draw per actor refresh generation, shared by all "
                         "actors.  The learner never carries it and "
                         "--refresh-scores removes it from every label.  "
                         "Measured one-sided cost at 0.5: -68 / -88 Elo vs the "
                         "clean net, so ~0.25 is the planned starting point.  "
                         "See --psqt-opponent and docs/Learning_Investigation.md")
    ap.add_argument("--psqt-opponent", choices=("anti", "clean", "same"), default="anti",
                    help="What the hypothesis plays against (default anti): "
                         "anti = +eps vs -eps, the antithetic pair (balanced "
                         "outcomes by construction); clean = +eps vs the current "
                         "net; same = both sides hold it, which only ENACTS the "
                         "hypothesis -- the trace then follows eps whatever its "
                         "sign (z ~ +27), so it is kept for reproduction only")
    ap.add_argument("--psqt-noise-ref", default=None, metavar="FILE",
                    help="Usage-weighted PSQT material reference for --psqt-noise. "
                         "Default: built automatically from the --continue "
                         "parent's final .nnue and root corpus into "
                         "<tag>_work/psqt_ref.txt (scripts/psqt_decomp.py "
                         "--write-ref, ~75 s)")
    ap.add_argument("--ladder", type=int, default=0, metavar="N",
                    help="During generation, bake a stamped .nnue every N games "
                         "into <tag>_work/ as <tag>-ladder-<games>g.nnue.  Gives "
                         "a rateable trajectory of the online phase, which is "
                         "the only way to tell a handoff overshoot from "
                         "equilibration (7.10)")
    ap.add_argument("--seed", type=int, default=None, metavar="N",
                    help="Override the generation seed (default: crc32 of --tag). "
                         "Pass a previous arm's seed to SEED-PAIR against it: "
                         "arm-to-arm variance from the seed alone is ~26 Elo "
                         "(7.11.9), which swamps most effects being measured. "
                         "Not inherited through --continue.")
    ap.add_argument("--opt-reset", action="store_true",
                    help="Online phase discards the Adam moments left by the "
                         "offline trainer (different objective, different "
                         "gradient scale).  See 7.10")
    ap.add_argument("--grad-norm", action="store_true",
                    help="Normalise gradients per position in BOTH phases so the "
                         "accumulated scale is batch-size independent.  See 7.10")
    ap.add_argument("--sparse-snr", type=float, default=0.0, metavar="F",
                    help="Online phase only: the learner applies just the top "
                         "fraction F of each weight section by Adam |m/sqrt(v)| "
                         "(0 = off).  TRAINING.md 'Sparse online updates'")
    ap.add_argument("--sparse-agree", type=float, default=0.0, metavar="TAU",
                    help="Online phase only: the learner applies just the weights "
                         "whose per-game gradient signs agree (0 = off)")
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
    ap.add_argument("--lr-sched", action="store_true",
                    help="Reduce-on-plateau online rate schedule (learner): the "
                         "rate is cut by --lr-sched-factor when the leaf statics' "
                         "outcome R2 stops improving over the leg.  The leg STARTS "
                         "at the rate its parent ended at (walking past "
                         "consolidations) unless --lr-scale is given; start a "
                         "fresh chain with an explicit --lr-scale (~5 for a "
                         "material init).  TRAINING.md 'Online rate schedule'")
    ap.add_argument("--lr-sched-window", type=int, default=None, metavar="GAMES",
                    help="R2 window, games (learner default 10000)")
    ap.add_argument("--lr-sched-min-windows", type=int, default=None, metavar="N",
                    help="Windows this session before the first decision (default 30)")
    ap.add_argument("--lr-sched-every", type=int, default=None, metavar="N",
                    help="Windows between decisions (default 10)")
    ap.add_argument("--lr-sched-t", type=float, default=None, metavar="T",
                    help="Confidence multiplier on the R2 slope's standard error "
                         "(default 2.0)")
    ap.add_argument("--lr-sched-delta", type=float, default=None, metavar="R2",
                    help="Minimal useful R2 progress per 10k games: cut only when "
                         "slope + T*SE is below it, i.e. on evidence of a plateau "
                         "(default 0.0002, m260929's rate at 3M games)")
    ap.add_argument("--lr-sched-factor", type=float, default=None, metavar="F",
                    help="Rate multiplier per cut (default 0.5)")
    ap.add_argument("--lr-sched-floor", type=float, default=None, metavar="LR",
                    help="Lowest rate the schedule cuts to (default 0.005)")
    ap.add_argument("--lr-scale", type=float, default=None,
                    help="Uniform multiplier on every online TDLeaf step during "
                         "generation (default 1.0 = unchanged).  The offline "
                         "phase is unaffected -- that is --bt-lr.  See "
                         "docs/history/Online_Learning_Investigation.md 7.9")
    ap.add_argument("--concurrency", type=int, default=9)
    ap.add_argument("--hash", type=int, default=128,
                    help="Per-actor hash size in MB passed to generation "
                         "(default 128; 16 is ~25%% faster but measured +8.9 +- "
                         "11.4 Elo weaker at fixed depth -- see "
                         "selfplay_run.py --hash and "
                         "docs/history/Online_Learning_Investigation.md 7.5)")
    ap.add_argument("--openings", default="training_openings.epd")
    ap.add_argument("--no-gen-pgn", action="store_false", dest="gen_pgn",
                    help="Skip the generation PGN.  It is ON by default: the "
                         "corpus is quiet-gated and the .tdg stream is consumed, "
                         "so the PGN is the only complete record of the games "
                         "played (TODO G1c).  Costs <0.5%% of generation wall "
                         "clock and ~304 MB gzip'd per 300k games; the "
                         "per-actor files are concatenated into "
                         "<tag>_work/<tag>_gen.pgn.gz at end of run (under "
                         "--keep-work they stay uncompressed in "
                         "<tag>_work/pgn/)")
    ap.set_defaults(gen_pgn=True)
    # Online generation is always the actor/learner split (scripts/selfplay_run.py):
    # concurrency-1 FROZEN actors play internal self-play and emit .tdg trajectories;
    # ONE learner consumes them with a single optimizer (sole .tdleaf.bin writer, no
    # multi-writer merge) and dumps the corpus TSVs.  Learner runs --refresh-scores
    # and actors --no-adjudication (both mandatory for online stability, see
    # docs/TRAINING.md).  There is no other generation mode.
    ap.add_argument("--games-per-actor", type=int, default=1000,
                    help="Actor respawn cadence / weight-refresh interval "
                         "(default 1000)")
    ap.add_argument("--no-repeat", action="store_true",
                    help="DEPRECATED no-op (kept for backward compatibility; the "
                         "actor/learner split plays each opening once, striped "
                         "across actors — there is no fastchess -games 2 -repeat "
                         "pairing to suppress).")
    ap.add_argument("--dedup-corpus", action="store_true",
                    help="DEPRECATED no-op: corpus assembly now always drops "
                         "duplicate rows (identical in every field except "
                         "gid).  Duplicate games straddle the trainer's "
                         "by-game train/val split (different gids), so "
                         "training on them both overfits and leaks "
                         "validation; frozen deterministic pairs are the "
                         "worst case (one unique game per opening).")
    ap.add_argument("--quiet-cp", type=int, default=1000,
                    help="TDLEAF_DUMP_QUIET_CP for generation: a row is dumped "
                         "when |cp - gate| <= this.  Default 1000 (effectively "
                         "open) since 2026-09-03 — every row now carries the "
                         "`gate` column, so the gate is re-cut at TRAINING time "
                         "with the trainer's --bt-quiet-cp and dumping narrow "
                         "only destroys information.  Costs the online phase "
                         "nothing: the gate is consulted in the dump path only, "
                         "never in the TD update.  Pass 60 to reproduce the "
                         "historical corpora")
    ap.add_argument("--bt-quiet-cp", type=int, default=60, metavar="CP",
                    help="Quiet gate applied at CORPUS ASSEMBLY: keep a row only "
                         "when |cp - gate| <= CP.  This is the width that "
                         "actually trains, and it is the counterpart of the wide "
                         "--quiet-cp dump — every row carries its `gate`, so the "
                         "decision is made here rather than being burned in at "
                         "generation.  Default 60: A2 found 60/120/200 flat "
                         "(+103.7/+100.7/+100.3) but ungated much worse (+67.5), "
                         "i.e. training on the raw wide dump costs ~28 Elo.  "
                         "Budget and quotas count only surviving rows.  0 "
                         "disables the re-cut and trains on the dump as-is.  "
                         "Corpora dumped before 2026-09-03 have no gate column "
                         "and pass through — they were gated at dump time.  "
                         "Since 2026-09-29 it applies only to rows WITHOUT a "
                         "`pv` column unless --bt-quiet-pv 0 (see there)")
    ap.add_argument("--bt-quiet-pv", type=int, default=2, metavar="K",
                    help="PV quietness for root rows that carry the dump's `pv` "
                         "column (dumped since 2026-09-28): train a row iff its "
                         "PV has no capture, check or promotion in the first K "
                         "plies (the root move and the reply at K=2), with NO "
                         "residual gate.  Default 2 since 2026-09-29: on the "
                         "4.5e6g corpus this (arm P1) scored +33.2 vs the 60 cp "
                         "residual gate's +8.3 (depth 8, 8000 games vs "
                         "classic_eval, same start state/games/budget).  Rows "
                         "without a `pv` column fall back to --bt-quiet-cp.  "
                         "0 = the old residual gate for every row")
    ap.add_argument("--bt-quiet-pv-cap", type=int, default=0, metavar="CP",
                    help="Under --bt-quiet-pv, also require |cp - gate| <= CP "
                         "(0 = no cap, the default).  200 is arm P2: +31.6, "
                         "indistinguishable from P1 while moving the net less")
    ap.add_argument("--bt-rescore", nargs="?", type=float, const=1.0, default=None,
                    metavar="FRAC",
                    help="Retarget every root label to its PV leaf, re-evaluated "
                         "on the weights training will START from, before corpus "
                         "assembly.  The stored label is the generator's search "
                         "score and goes stale as the net passes the generator; "
                         "the leaf sits ~8 ply down the PV, so eval_now(leaf) - "
                         "eval_now(root) still carries the search's verdict.  "
                         "Bare flag = full retarget; FRAC blends "
                         "cp' = (1-f)*cp + f*eval_now(leaf).  Requires "
                         "--bt-rows root, and every source must carry leaf rows "
                         "(raw dumps do; a root-only archive does not).  "
                         "MEASURED NULL on a mature chain: -2.5 +- 21.0 Elo "
                         "(Online_Learning_Investigation.md 7.7), where the "
                         "bootstrap was saturated — untested below saturation")
    ap.add_argument("--no-offline", action="store_true",
                    help="Generate, then promote the post-online net as the "
                         "final with no corpus assembly or offline training, "
                         "and still run the gauntlets and write the sidecar "
                         "(offline_skipped).  For legs whose online phase "
                         "gains on its own (sparse online updates, whose "
                         "offline phase read -9/-10 on m260929-9.5e6g-z3).  "
                         "The raw dumps are still written and kept, so later "
                         "--consolidate windows can use the leg")
    ap.add_argument("--skip-train", action="store_true",
                    help="Skip offline training (generate-only)")
    ap.add_argument("--consolidate", type=int, default=0, metavar="N",
                    help="Whole-history offline consolidation: no new games; "
                         "the last N legs of the --continue chain (raw dumps, "
                         "the --continue leg included) are paired root-to-leaf, "
                         "every root label is re-scored to its PV leaf on the "
                         "starting net (the --continue leg's final), and ALL "
                         "training rows are consolidated.  Shorthand for "
                         "--skip-online --corpus-window N --bt-rescore 1.0 "
                         "--corpus-weight game --corpus-rows all --bt-rows root; "
                         "the sidecar records gen_mode 'consolidation' so the "
                         "run is a chain step.  Measured (Learning_Investigation "
                         "1 W): 10 legs, 382.5M rows, two epochs: +60 at depth 8 "
                         "and +42 at 3+0.05 over the starting net")
    ap.add_argument("--retarget-jobs", type=int, default=8, metavar="J",
                    help="Sources re-labelled in parallel under --bt-rescore "
                         "(default 8)")
    ap.add_argument("--assemble-only", action="store_true",
                    help="Assemble <tag>_work/corpus.tsv and stage the trainer "
                         "inputs in <tag>_work/train/ (binary, net, starting "
                         "state), print the exact --batch-train command, and "
                         "exit -- for windows too large to hold the assembly's "
                         "dedup set and the trainer's records in RAM at once "
                         "(~37 + 40 B/row).  No ladder, promotion or gauntlet")
    ap.add_argument("--corpus", action="append", default=[],
                    help="Extra corpus TSV(s) to include in training (repeatable)")
    ap.add_argument("--corpus-window", type=int, default=0, metavar="N",
                    help="Dilute this run's dump with the archived corpora of "
                         "up to N prior iterations from the --continue chain, "
                         "holding the TOTAL row count fixed (see --corpus-rows) "
                         "so epoch cost is unchanged.  Measured worth ~45 Elo: "
                         "row-matched arms differing only in game diversity "
                         "scored +112.9 (500k games) vs +148.7 (2.5M games) "
                         "against the classical anchor.  0 disables the window "
                         "and trains on this run's corpus alone (the pre-A1 "
                         "behaviour).  Needs --continue to find the chain. "
                         "Default: 0 since 2026-09-15 (was 4) — the new chain "
                         "starts deliberately clean, with offline-stage "
                         "optimisations deferred until the net is established. "
                         "Note this gives up the ~45 Elo of game diversity "
                         "quoted above; revisit once the chain is running.")
    ap.add_argument("--corpus-weight", choices=["source", "game"], default="game",
                    help="How the row budget is split across corpus sources. "
                         "'source' (default) gives every ITERATION an equal share; "
                         "'game' splits proportionally to available rows so every "
                         "GAME carries equal weight.  Identical whenever the legs "
                         "are the same size (the whole m260720 chain), but they "
                         "diverge sharply otherwise: a 300k-game leg windowed "
                         "with two 100k-game legs gives the FRESH games 30 "
                         "rows/game against 91 for the stale ones under 'source'. "
                         "Neither is universally right — 'source' protects the "
                         "multi-generation mixture when one leg dwarfs the rest, "
                         "'game' stops a small stale leg outweighing a large "
                         "fresh one.  Does not change how many distinct games "
                         "reach the corpus, only their relative weight")
    ap.add_argument("--corpus-rows", type=lambda v: -1 if v == "all" else int(v),
                    default=0, metavar="N|all",
                    help="Total row budget for the assembled corpus, split "
                         "evenly across this run's dump and each window corpus. "
                         "0 (default) = auto: match this run's own dump row "
                         "count, so the window changes WHICH games the rows "
                         "come from without changing how many there are.  "
                         "'all' = every eligible row of every source")
    ap.add_argument("--corpus-window-max-stale", type=float, default=0.0,
                    metavar="ELO",
                    help="Drop window corpora whose GENERATOR rates more than "
                         "ELO below the freshest generator in the window "
                         "(corpus labels distil their generator, so a stale "
                         "corpus pulls the net backwards through the eval "
                         "bootstrap).  0 (default) = no filter; the generator "
                         "Elo of every corpus is logged either way")
    ap.add_argument("--bt-threads", type=int, default=8,
                    help="Worker threads for within-batch gradient compute "
                         "(single-process; default 8)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bt-lr", type=float, default=1.0,
                    help="Offline LR multiplier on the TDLEAF_ADAM_*_LR0 constants. "
                         "Default 1.0 since 2026-09-15: the constants were rescaled to "
                         "0.25x so BOTH phases now run at scale 1.0 on one shared LR set "
                         "(the old offline effective LR).  Was 0.25 against online 1.0, "
                         "i.e. online ran 4x hotter than offline.")
    ap.add_argument("--bt-lambda", type=float, default=1.0)
    ap.add_argument("--bt-K", type=float, default=220.0)
    ap.add_argument("--bt-batch", type=int, default=512)
    ap.add_argument("--bt-leaf-lambda", type=float, default=None,
                    help="Outcome-weight ceiling for depth-0 (leaf) rows "
                         "(default: same as --bt-lambda)")
    ap.add_argument("--bt-td-lambda", type=float, default=None,
                    help="Result decay per ply from the game end "
                         "(default: trainer's TDLEAF_LAMBDA; 1.0 = flat blend)")
    ap.add_argument("--bt-loss-gamma", type=float, default=None,
                    help="Focal-gamma loss exponent (d(1-d))^gamma: "
                         "1.0=MSE (default), 0.0=cross-entropy, 0.5=between")
    ap.add_argument("--bt-rows", choices=["leaf", "root", "both"],
                    default="root",
                    help="Which corpus rows to train on, by the depth column: "
                         "'root' (depth > 0, search-score labels), 'leaf' "
                         "(depth 0, the generator's own static eval), or "
                         "'both'.  Default 'root' since 2026-09-03: at a fixed "
                         "row budget root-only beat leaf-only by +35.6 +- 11.0 "
                         "head-to-head and the natural mix by +46 on the "
                         "foreign anchor, so the ~54%% of every corpus that is "
                         "leaf rows was worse than useless at the margin "
                         "(docs/history/Offline_Learning_Investigation.md Part 3).  "
                         "Budget and quotas count only the selected row type, "
                         "and the archived corpus.tsv.gz holds only that type "
                         "— use 'both' to keep the full mix.  "
                         "NOTE the outcome/eval blend (--bt-lambda / "
                         "--bt-leaf-lambda / --bt-td-lambda) was calibrated on "
                         "the MIXTURE and has never been retuned per row type; "
                         "see Part 3.5")
    ap.add_argument("--gauntlet", nargs="*", default=[],
                    help="Opponent binaries in learn/ for the FINAL gauntlet "
                         "(rates the promoted best-epoch net; empty = skip). "
                         "The --gauntlet-epochs ladder opponent is independent "
                         "(always the pre-offline-training net).")
    ap.add_argument("--gauntlet-anchors", nargs="*", default=None,
                    help="Fixed opponent binaries in learn/ for the final "
                         "gauntlet, carried forward automatically across a "
                         "--continue chain (default: inherited from "
                         "--continue's sidecar, or empty; pass with no "
                         "arguments to explicitly clear the inherited list). "
                         "Combined with --gauntlet and (under --continue) "
                         "Leaf_v<PREV_TAG>-final.")
    ap.add_argument("--gauntlet-games", type=int, default=1000)
    ap.add_argument("--tc", default="3+0.05",
                    help="Time control for the final gauntlet when it is NOT "
                         "run at a fixed depth, and always for the "
                         "--tc-anchor continuity match (default 3+0.05)")
    ap.add_argument("--gauntlet-depth", type=int, default=0, metavar="N",
                    help="Run the final gauntlet at fixed depth N instead of "
                         "--tc (0 = off).  Isolates EVAL quality: a fixed "
                         "depth quotients out both nps and nodes-to-depth, so "
                         "what is left is how good the evaluation is at a "
                         "fixed search.  Reproducible and load-immune, so "
                         "--gauntlet-concurrency can be the full core count.  "
                         "Measured at depth 8: ~10x cheaper per game than "
                         "3+0.05, so 4000 games cost ~4.5 min and land the "
                         "same signal-to-noise the 1000-game 3+0.05 gauntlet "
                         "gets in ~22 min.  ⚠️ The Elo is on a COMPRESSED, "
                         "depth-dependent scale (~0.5x of 3+0.05 on the one "
                         "leg measured, and the ratio vs classic_eval runs "
                         "0.25-1.0 along the m260720 chain): never mix it "
                         "with a time-control number.  See "
                         "docs/Learning_Investigation.md")
    ap.add_argument("--gauntlet-concurrency", type=int, default=None,
                    metavar="N",
                    help="Concurrency for the final gauntlet (default: 8 "
                         "under --tc, os.cpu_count() under --gauntlet-depth, "
                         "where contention cannot change the result)")
    ap.add_argument("--tc-anchor-games", type=int, default=1000, metavar="N",
                    help="Games for the --tc continuity match that runs "
                         "<tag>-final against each --gauntlet-anchors "
                         "opponent at --tc when the main gauntlet is at a "
                         "fixed depth (default 1000, the historical n).  This "
                         "is what keeps the chain's recorded 3+0.05 ladder "
                         "going, and the only thing that would catch a change "
                         "improving eval-per-node while costing search speed.")
    ap.add_argument("--no-tc-anchor", action="store_true",
                    help="Skip the --tc continuity match against the gauntlet "
                         "anchors (only meaningful with --gauntlet-depth)")
    ap.add_argument("--gauntlet-epochs", action="store_true",
                    help="Fast per-epoch ladder: after each epoch's training, "
                         "rate that snapshot vs the net as it stood BEFORE "
                         "offline training (post-online checkpoint, or the "
                         "incoming state under --skip-online) — measures what "
                         "consolidation added.  Independent of --gauntlet.")
    ap.add_argument("--offline-accept-negative", action="store_true",
                    help="Promote the best ladder epoch even when NO epoch beats "
                         "the pre-offline net.  Default (since 2026-09-29): keep "
                         "the pre-offline net as the final (picked_epoch 0, "
                         "offline_rejected in the sidecar) -- m260929-2e5g's "
                         "offline phase lost ~31 on the ladder and ~16 on the "
                         "depth-8 anchor and the old rule promoted it anyway.  "
                         "Needs --gauntlet-epochs; without the ladder the last "
                         "epoch is promoted as before")
    ap.add_argument("--gauntlet-tdleaf", action="store_true",
                    help="Also rate the net as it ENTERED offline training "
                         "(post-online checkpoint, or the incoming state "
                         "under --skip-online): save it permanently to "
                         "learn/ as <tag>-tdleaf.nnue + Leaf_v<tag>-tdleaf "
                         "and run it through the same final gauntlet "
                         "(opponents, --gauntlet-games, --tc).  Gives every "
                         "run a same-conditions baseline so per-iteration "
                         "deltas read directly from one sidecar.  Under "
                         "TDLEAF_FREEZE this net is identical to the "
                         "incoming seed — the gauntlet still measures the "
                         "baseline under THIS run's conditions.")
    ap.add_argument("--epoch-games", type=int, default=1000,
                    help="Games per epoch-ladder match (default 1000)")
    ap.add_argument("--epoch-tc", default="1+0.01",
                    help="Epoch-ladder time control, used when --epoch-depth "
                         "is not set (default 1+0.01)")
    ap.add_argument("--epoch-depth", type=int, default=0, metavar="N",
                    help="Run the epoch ladder at fixed depth N instead of "
                         "--epoch-tc (0 = off).  Same instrument as "
                         "--gauntlet-depth; the ladder is a pure within-family "
                         "contrast, so it is the natural first thing to "
                         "convert.  The trainer is still SIGSTOPped for the "
                         "duration of each ladder match.")
    ap.add_argument("--epoch-concurrency", type=int, default=None, metavar="N",
                    help="Concurrency for epoch-ladder matches (default: 8 "
                         "under --epoch-tc, os.cpu_count() under "
                         "--epoch-depth)")
    ap.add_argument("--no-final-gauntlet", action="store_true",
                    help="Skip the final full gauntlet (with --gauntlet-epochs, "
                         "for ladder-only runs — no --gauntlet opponents needed)")
    ap.add_argument("--force", action="store_true",
                    help="Reuse an existing <tag>_work directory")
    ap.add_argument("--recompile", action="store_true",
                    help="Force recompile of helper binaries")
    ap.add_argument("--keep-epoch-states", action="store_true",
                    help="Keep every epoch's .tdleaf.bin in <tag>_work/train/ "
                         "(default: only the promoted epoch's state survives; "
                         "the corresponding .nnue is always regenerable via "
                         "Leaf_vbt --write-nnue and is never kept)")
    ap.add_argument("--keep-work", action="store_true",
                    help="Skip all end-of-run pruning inside <tag>_work/ "
                         "(raw dumps, non-winning epoch .nnue, epoch-ladder "
                         "PGNs, epoch rating binaries all stay; corpus.tsv "
                         "stays uncompressed) — <tag>_work/ is never deleted "
                         "either way, this only controls pruning aggressiveness")
    args = ap.parse_args()

    if args.no_offline and (args.skip_online or args.consolidate or args.skip_train
                            or args.assemble_only or args.corpus):
        die("--no-offline promotes this run's post-online net: it needs a "
            "generation phase and no offline options (--skip-online, "
            "--consolidate, --skip-train, --assemble-only, --corpus)")
    if args.consolidate:
        if not args.continue_tag:
            die("--consolidate needs --continue: it consolidates the last N legs "
                "of that chain, starting from that leg's final net")
        args.skip_online = True
        args.corpus_window = args.consolidate
        if args.bt_rescore is None:
            args.bt_rescore = 1.0
        args.corpus_weight = "game"
        args.corpus_rows = -1
        args.bt_rows = "root"

    # Validate before anything has side effects — promoting --state to the live
    # state happens further down, and a run that dies after that has already
    # overwritten it.
    if args.bt_rescore is not None:
        if args.bt_rows != "root":
            die(f"--bt-rescore needs --bt-rows root (got {args.bt_rows}): it "
                f"rewrites ROOT labels from their paired leaf, so training on "
                f"leaf rows that kept their own labels alongside is incoherent")
        if not 0.0 < args.bt_rescore <= 1.0:
            die(f"--bt-rescore {args.bt_rescore} out of range: expected "
                f"0 < FRAC <= 1 (bare flag = 1.0 = full retarget)")

    # ---- rating-budget resolution -----------------------------------------
    # A fixed depth makes a match reproducible and load-immune, so concurrency
    # is free; a time control does not, so it stays capped at 8.  match.py
    # picks `-tc inf` on its own once a depth is passed.
    if args.gauntlet_depth < 0 or args.epoch_depth < 0:
        die("--gauntlet-depth / --epoch-depth must be >= 0 (0 = use the TC)")
    all_cores = os.cpu_count() or 8
    if args.gauntlet_concurrency is None:
        args.gauntlet_concurrency = all_cores if args.gauntlet_depth else 8
    if args.epoch_concurrency is None:
        args.epoch_concurrency = all_cores if args.epoch_depth else 8

    if args.no_repeat:
        log("note: --no-repeat is now always on — the flag is a no-op")
    if args.dedup_corpus:
        log("note: --dedup-corpus is now always on — the flag is a no-op")

    if Path.cwd().resolve() != LEARN_DIR.resolve():
        die(f"run from {LEARN_DIR} (cwd is {Path.cwd()})")

    # ---- --continue: chain --net/--state/--gauntlet-anchors from a prior run
    continue_json = None
    if args.continue_tag:
        sidecar = LEARN_DIR / f"{args.continue_tag}_final.json"
        if not sidecar.is_file():
            die(f"--continue {args.continue_tag}: sidecar not found: {sidecar} "
                f"(pre-migration or wrong tag — pass --net/--state explicitly "
                f"instead)")
        with open(sidecar) as f:
            continue_json = json.load(f)
        log(f"--continue {args.continue_tag}: net={continue_json['net']} "
            f"cumulative_games so far={continue_json['cumulative_games']:,}")

    if args.net is None:
        args.net = continue_json["net"] if continue_json else DEFAULT_NET
    if args.state is None and args.continue_tag:
        args.state = str(LEARN_DIR / f"{args.continue_tag}_final.tdleaf.bin")
    # Online rate: explicit --lr-scale wins; under --lr-sched a chained leg
    # resumes from where its parent's schedule left the rate; else 1.0.
    lr_scale_source = "explicit" if args.lr_scale is not None else "default"
    if args.lr_scale is None and args.lr_sched and args.continue_tag:
        inh = inherited_lr_scale(args.continue_tag)
        if inh is not None:
            args.lr_scale, lr_scale_source = inh[0], f"inherited ({inh[1]})"
    if args.lr_scale is None:
        args.lr_scale = 1.0
    if args.lr_sched:
        log(f"online rate {args.lr_scale:g} ({lr_scale_source}), reduce-on-plateau schedule on")
    lr_scale_end = lr_sched_cuts = lr_sched_r2 = None

    if args.gauntlet_anchors is None:
        args.gauntlet_anchors = (continue_json["gauntlet_anchors"]
                                  if continue_json else [])

    # Anchors carry the chain: they are the only ratings comparable across
    # legs, so a missing anchor binary silently costs a leg its continuity.
    # Check BEFORE generation — the gauntlet-time warning arrives hours late,
    # after the games it was supposed to guard have already been played, and
    # it scrolls past in a long run (m260925-1e5g lost Leaf_vmaterial_eval
    # exactly this way).  One-off --gauntlet opponents stay a warning.
    missing_anchors = [a for a in args.gauntlet_anchors
                       if not (LEARN_DIR / a).is_file()]
    if missing_anchors:
        die(f"gauntlet anchor(s) not found in {LEARN_DIR}: "
            f"{', '.join(missing_anchors)}.  Anchors are the chain's only "
            f"cross-leg comparable rating, so this is fatal rather than a "
            f"warning.  Build the binary (e.g. `perl comp.pl material_eval "
            f"MATERIAL_ONLY=1`), or drop it from --gauntlet-anchors.")

    net_path = LEARN_DIR / args.net
    netbase = args.net[:-5] if args.net.endswith(".nnue") else args.net
    live_td = LEARN_DIR / f"{netbase}.tdleaf.bin"

    work = LEARN_DIR / f"{args.tag}_work"
    lrsched_out = work / "lrsched.json"   # learner's schedule state (--lr-sched)
    if work.exists() and not args.force:
        die(f"{work} exists — use --force to reuse it")
    work.mkdir(exist_ok=True)

    # ---- Phase 0: initialise a fresh network -----------------------------
    # Turns the loop into a start-to-finish run: create --net (+ its companion
    # .tdleaf.bin, which becomes the live training state) from scratch, then fall
    # through into online generation exactly as if the net had been provided.
    if args.init_nnue:
        if args.state:
            die("--init-nnue creates a fresh training state; don't also pass --state")
        # Refuse to clobber existing artifacts.  The engine's --init-nnue also
        # refuses to merge-save over an existing companion, but a pre-existing
        # .nnue would be silently overwritten, so guard both here.
        if net_path.is_file() or live_td.is_file():
            die(f"--init-nnue would overwrite existing {net_path.name} or "
                f"{live_td.name} — remove them first")
        # Any TDLeaf binary can init; reuse the trainer binary (compiled against
        # --net, but --init-nnue writes a fresh net rather than reading one, so
        # the not-yet-existing net file is fine at compile time without EMBED).
        init_bin_learn = compile_binary("bt", args.net, tdleaf=True,
                                        force=args.recompile)
        flag = {"material":  "--init-nnue",
                "classical": "--init-nnue-classical",
                "noprior":   "--init-nnue-noprior"}[args.init_nnue]
        log(f"initialising fresh net {net_path.name} (prior={args.init_nnue})")
        sh([f"./{init_bin_learn.name}", flag, "--write-nnue", net_path], cwd=LEARN_DIR)
        init_bin_learn.unlink()
        if not net_path.is_file() or not live_td.is_file():
            die(f"--init-nnue did not produce {net_path.name} + {live_td.name}")

    if not net_path.is_file():
        die(f"base net not found: {net_path}")

    # ---- Binaries --------------------------------------------------------
    # Only train_hl_a is needed: the actor/learner split runs frozen actors and
    # one learner, all from the same binary.
    bt_bin = compile_binary("bt", args.net, tdleaf=True, force=args.recompile)
    if not args.skip_online:
        tr_a = compile_binary("train_hl_a", args.net, tdleaf=True, force=args.recompile)

    # ---- Phase 1: promote state -----------------------------------------
    if args.state:
        state = Path(args.state)
        if not state.is_file():
            die(f"--state not found: {state}")
        # If --state already IS the live companion, it's already promoted — skip
        # the copy (shutil.copy2 raises SameFileError on a self-copy).
        if state.resolve() == live_td.resolve():
            log(f"--state is already the live state ({live_td.name}) — "
                f"starting from it as-is")
        else:
            # Pairing pre-flight: the state must have been trained against the
            # SAME base .nnue (--net).  The engine refuses a mismatched pair at
            # load but then falls back to the raw .nnue and keeps running — this
            # check fails loudly up front instead.  Compared via the v10 content
            # hash stored in the live (known-paired) .tdleaf.bin.
            sh_state = tdleaf_content_hash(state)
            sh_live  = tdleaf_content_hash(live_td) if live_td.is_file() else None
            if sh_state is not None and sh_live is not None and sh_state != sh_live:
                die(f"--state {state} was trained against a different base .nnue "
                    f"(state hash 0x{sh_state:08X} != live 0x{sh_live:08X} for "
                    f"{args.net}).  Wrong --net or wrong --state.")
            if live_td.is_file():
                backup = LEARN_DIR / f"{netbase}.tdleaf.bin-pre{args.tag}"
                log(f"backing up live state -> {backup.name}")
                shutil.copy2(live_td, backup)
            log(f"promoting {state} -> {live_td.name}")
            shutil.copy2(state, live_td)

    dump_files = []

    # ---- Phase 2: online generation with dumping -------------------------
    if not args.skip_online:
        env = dict(os.environ)
        env["TDLEAF_DUMP_TSV"] = str(work / args.tag)
        env["TDLEAF_DUMP_QUIET_CP"] = str(args.quiet_cp)
        log(f"online generation: {args.games} games at depth {args.depth} "
            f"(dump -> {work}/{args.tag}.*)")
        # Actors stripe the shuffled opening book; openings recycle once --games
        # exceeds the book size (the extra games repeat openings) — warn.
        opening_file = LEARN_DIR / args.openings
        if opening_file.is_file():
            n_openings = sum(1 for _ in open(opening_file))
            if args.games > n_openings:
                log(f"WARNING: --games {args.games} exceeds the opening book "
                    f"({n_openings} lines in {args.openings}) — openings will "
                    f"recycle past one pass")
        # Stage-1 actor/learner: selfplay_run.py drives concurrency-1 frozen
        # actors + one learner (single optimizer, sole state writer).  The
        # learner inherits this env, so it produces the corpus dump; actors are
        # forced frozen by the driver.
        blob = (LEARN_DIR / "Leaf_vtrain_hl_a").read_bytes()
        if b"--learn-stream" not in blob:
            die("Leaf_vtrain_hl_a predates the --learn-stream driver — "
                "rerun with --recompile")
        seed = (args.seed if args.seed is not None
                else zlib.crc32(args.tag.encode()) & 0x7FFFFFFF)
        n_actors = max(1, int(args.concurrency) - 1)
        psqt_ref = None
        if args.psqt_noise > 0:
            psqt_ref = args.psqt_noise_ref
            if psqt_ref is None:
                # The material reference must come from positions the net
                # actually plays: the parent leg's root corpus, weighted by
                # usage, against the parent's final weights (the actors' start).
                if not args.continue_tag:
                    die("--psqt-noise without --psqt-noise-ref needs --continue "
                        "(the reference is built from the parent leg's corpus)")
                pnet = LEARN_DIR / f"{args.continue_tag}_final.nnue"
                pdir = LEARN_DIR / f"{args.continue_tag}_work"
                if not pnet.is_file() or not list(pdir.glob("*root.tsv*")):
                    die(f"--psqt-noise: need {pnet.name} and {pdir.name}/*root.tsv* "
                        f"to build the material reference, or pass --psqt-noise-ref")
                psqt_ref = str(work / "psqt_ref.txt")
                log(f"building PSQT material reference from {args.continue_tag} "
                    f"-> {psqt_ref}")
                sh(["python3", SCRIPT_DIR / "psqt_decomp.py", pnet,
                    "--positions", str(pdir / "*root.tsv*"),
                    "--write-ref", psqt_ref], cwd=LEARN_DIR)
            log(f"PSQT hypotheses: frac {args.psqt_noise}, opponent "
                f"{args.psqt_opponent}, reference {psqt_ref}")
        traj_dir = work / "traj"
        traj_dir.mkdir(exist_ok=True)
        log(f"actor/learner generation: {n_actors} actors + 1 learner "
            f"(refresh every {args.games_per_actor} games/actor, "
            f"seed {seed}); logs -> {traj_dir}/")
        sh(["python3", SCRIPT_DIR / "selfplay_run.py",
            "--binary", "Leaf_vtrain_hl_a",
            "--epd", args.openings,
            "--actors", n_actors,
            "--hash", args.hash,
            "--depth", args.depth,
            "--nodes", args.nodes,
            "--games-per-actor", args.games_per_actor,
            "--total-games", args.games,
            "--traj-dir", traj_dir,
            *(["--pgn-dir", str(work / "pgn")] if args.gen_pgn else []),
            "--tdleaf-out", f"{netbase}.tdleaf.bin",
            "--delete-consumed", "--refresh-scores",
            "--lr-scale", args.lr_scale,
            *(["--lr-sched", "--lr-sched-out", str(lrsched_out)] if args.lr_sched else []),
            *[x for opt in ("window", "min_windows", "every", "t", "delta", "factor", "floor")
              if getattr(args, "lr_sched_" + opt) is not None
              for x in ("--lr-sched-" + opt.replace("_", "-"),
                        getattr(args, "lr_sched_" + opt))],
            *(["--sparse-snr", args.sparse_snr] if args.sparse_snr > 0 else []),
            *(["--sparse-agree", args.sparse_agree,
               "--sparse-agree-min", args.sparse_agree_min]
              if args.sparse_agree > 0 else []),
            *(["--sparse-z", args.sparse_z] if args.sparse_z > 0 else []),
            *(["--sparse-shrink", args.sparse_shrink] if args.sparse_shrink > 0 else []),
            *(["--publish", str(work / f"{args.tag}-ladder.nnue"),
               "--publish-every", str(args.ladder), "--publish-stamped"]
              if args.ladder else []),
            *(["--opt-reset"] if args.opt_reset else []),
            *(["--grad-norm"] if args.grad_norm else []),
            *(["--eval-noise", args.eval_noise] if args.eval_noise else []),
            *(["--psqt-noise", args.psqt_noise, "--psqt-opponent", args.psqt_opponent,
               "--psqt-noise-ref", psqt_ref] if args.psqt_noise > 0 else []),
            "--seed", seed],
           cwd=LEARN_DIR, env=env)

        # The learner's rate schedule outcome (--lr-sched): the rate the leg
        # ended at, the cuts it made and its R² windows -> sidecar.
        if args.lr_sched:
            if lrsched_out.is_file():
                with open(lrsched_out) as f:
                    ls = json.load(f)
                lr_scale_end = ls.get("lr_scale_end")
                lr_sched_cuts = ls.get("cuts")
                lr_sched_r2 = [[w["games"], w["r2"], w["lr"]] for w in ls.get("windows", [])]
                log(f"rate schedule: {args.lr_scale:g} -> {lr_scale_end:g} "
                    f"({len(lr_sched_cuts or [])} cut(s), {len(lr_sched_r2)} R² windows)")
            else:
                log(f"WARNING: --lr-sched but no {lrsched_out.name}; "
                    f"lr_scale_end left unset")

        # Phase 3: checkpoint post-generation state
        ckpt = LEARN_DIR / f"{netbase}.tdleaf.bin-{args.tag}-online"
        log(f"checkpointing post-generation state -> {ckpt.name}")
        shutil.copy2(live_td, ckpt)

        # Drift canary: Leaf_vtrain_hl_a loads the just-checkpointed live state.
        piece_value_canary("Leaf_vtrain_hl_a", LEARN_DIR, f"{args.tag}-online")

        dump_files = sorted(work.glob(f"{args.tag}.*.tsv"))
        if not dump_files:
            die("online phase produced no dump files")
        log(f"{len(dump_files)} dump files")

    else:
        # Resume path: --skip-online over an existing work dir (--force) reuses
        # the dumps already generated there, so a crashed run continues from the
        # consolidation phase without re-running generation or re-passing every
        # dump as --corpus.
        existing = sorted(work.glob(f"{args.tag}.*.tsv"))
        if existing:
            dump_files = existing
            log(f"reusing {len(dump_files)} existing dump file(s) from {work.name}")

    if args.skip_train:
        log("generate-only mode: done.")
        return

    # --no-offline: no corpus is assembled; the sidecar's corpus fields stay empty.
    sources, sizes, per_source = [], [], []
    rows = gid_next = 0
    if not args.no_offline:
        # ---- Phase 4: assemble corpus ----------------------------------------
        primary = dump_files + [Path(c) for c in args.corpus]
        for c in primary:
            if not c.is_file():
                die(f"corpus not found: {c}")

        # Multi-iteration corpus window (arm A1).  Consolidating one iteration's own
        # dump leaves ~45 Elo on the table: two arms with IDENTICAL row counts,
        # epochs, optimizer steps and wall clock, differing only in how many
        # distinct games the rows came from, scored +112.9 (500k games) and +148.7
        # (2.5M games) against the classical anchor, and the diverse arm won the
        # head-to-head by +45.4 +- 11.1.  So dilute the fresh dump with archived
        # corpora from the --continue chain at a FIXED total row count — the window
        # changes which games the rows come from, not how many.
        # See docs/history/Offline_Learning_Investigation.md Part 2.
        window = []
        if args.corpus_window > 0:
            if args.continue_tag:
                window = chain_corpora(args.continue_tag, args.corpus_window,
                                       args.gauntlet_anchors)
                if not window:
                    log(f"--corpus-window {args.corpus_window}: no archived corpora "
                        f"found on the {args.continue_tag} chain")
            else:
                log(f"--corpus-window {args.corpus_window} needs --continue to walk "
                    f"the chain — training on this run's corpus alone")

        # Staleness filter.  Corpus labels distil their generator, so a corpus made
        # by a much weaker net drags the student back through the (1-w) eval
        # bootstrap term that carries ~70% of the target weight.
        if window and args.corpus_window_max_stale > 0:
            known = [e for _, _, e in window if e is not None]
            if known:
                best = max(known)
                kept = []
                for tag, path, elo in window:
                    if elo is not None and best - elo > args.corpus_window_max_stale:
                        log(f"  window: dropping {tag} — generator {elo:+.1f} is "
                            f"{best - elo:.1f} Elo below the freshest "
                            f"({best:+.1f}), over --corpus-window-max-stale "
                            f"{args.corpus_window_max_stale:.1f}")
                    else:
                        kept.append((tag, path, elo))
                window = kept

        # Sources: this run's dump(s) + --corpus as one unit, then one per window
        # corpus.  Row quotas are split evenly across sources (capped at each
        # source's size) so the budget buys as many distinct games as possible.
        # A window-only run (--skip-online --continue, no --corpus) is legitimate:
        # it re-consolidates the chain's archived games without generating any.
        sources = ([("this run", primary, None)] if primary else []) \
                  + [(t, list(f), e) for t, f, e in window]
        if not sources:
            die("nothing to train on (no dumps, no --corpus, and no window corpora "
                "— pass --corpus, or --continue with --corpus-window)")

        # ---- Phase 3.5: retarget root labels to their rescored PV leaves -------
        if args.bt_rescore is not None:
            rt_dir = work / "retarget"
            rt_dir.mkdir(exist_ok=True)
            shutil.copy2(bt_bin, rt_dir / "Leaf_vbt")
            shutil.copy2(net_path, rt_dir / args.net)
            shutil.copy2(live_td, rt_dir / f"{netbase}.tdleaf.bin")
            log(f"--bt-rescore {args.bt_rescore:g}: relabelling root rows from their "
                f"PV leaf on the seed weights ({live_td.name})")
            # Pre-filter root rows on the label-independent part of the training
            # rule (PV mode only), so ~45% fewer rows are paired and rescored, and
            # retarget the sources in parallel -- each is an independent stream of
            # gzip + Python, ~10-15 min alone for a 500k-game leg.
            keep = (functools.partial(root_row_trainable, pv_k=args.bt_quiet_pv)
                    if args.bt_quiet_pv > 0 else None)
            jobs = max(1, min(len(sources), args.retarget_jobs))
            log(f"  retargeting {len(sources)} source(s), {jobs} in parallel")
            with concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as ex:
                outs = list(ex.map(retarget_source,
                                   [t for t, _, _ in sources],
                                   [f for _, f, _ in sources],
                                   [rt_dir] * len(sources),
                                   [args.bt_rescore] * len(sources),
                                   [keep] * len(sources),
                                   [max(2, 16 // jobs)] * len(sources)))
            retargeted, unpairable = [], []
            for (tag, files, elo), out in zip(sources, outs):
                if out is None:
                    unpairable.append(tag)
                else:
                    retargeted.append((tag, [out], elo))
            # A corpus where some labels are retargeted and some are not answers no
            # question at all, so refuse rather than warn.
            if unpairable:
                die(f"--bt-rescore: no leaf rows in {', '.join(unpairable)} — that "
                    f"source is a root-only archive and cannot be paired.  Retarget "
                    f"needs every source paired; lower --corpus-window to exclude "
                    f"it, or drop --bt-rescore")
            sources = retargeted

        axes = {_corpus_is_game_ply(c) for _, files, _ in sources for c in files}
        if len(axes) > 1:
            die("cannot mix game-ply-axis and legacy record-index corpora in one "
                "run — the ply column means different things; train them separately")
        game_ply_axis = axes.pop()

        # Quotas are computed over the rows that will actually be TRAINED ON, so a
        # row-type filter shrinks the corpus rather than silently shrinking the
        # budget: with --bt-rows root over a natural corpus, filtering after
        # sampling would have delivered ~45% of the requested rows.
        row_kind = ROW_KIND[args.bt_rows]
        quiet = (args.bt_quiet_cp, args.bt_quiet_pv, args.bt_quiet_pv_cap)
        log("counting corpus rows (cached as <corpus>.rows) ...")
        sizes = [sum(corpus_row_counts(c, quiet)[row_kind] for c in files)
                 for _, files, _ in sources]
        if args.bt_quiet_pv > 0:
            log(f"--bt-quiet-pv {args.bt_quiet_pv}: rows with a `pv` column train iff "
                f"no capture/check/promotion in the first {args.bt_quiet_pv} PV plies"
                + (f" and |cp - gate| <= {args.bt_quiet_pv_cap}"
                   if args.bt_quiet_pv_cap > 0 else "")
                + f"; rows without one use --bt-quiet-cp {args.bt_quiet_cp}")
        elif args.bt_quiet_cp > 0:
            log(f"--bt-quiet-cp {args.bt_quiet_cp}: budget and quotas count only rows "
                f"within the gate (dump gate was --quiet-cp {args.quiet_cp})")
        if row_kind:
            log(f"--bt-rows {args.bt_rows}: budget and quotas count {args.bt_rows} "
                f"rows only")
            log(f"NOTE: {work.name}/corpus.tsv.gz will archive {args.bt_rows} rows "
                f"only — the other row type is dropped at assembly.  The raw "
                f"dumps (both row types, root `pv` column included) are kept, "
                f"gzipped in place, at end of run.")
        if args.corpus_rows == -1:
            budget = sum(sizes)    # --corpus-rows all
        elif args.corpus_rows > 0:
            budget = args.corpus_rows
        elif len(sources) > 1:
            budget = sizes[0]      # auto: hold the total at this run's own dump size
        else:
            budget = sum(sizes)    # no window and no explicit budget -> no thinning
        quota = share_quotas(sizes, budget, args.corpus_weight)

        log(f"corpus window: {len(sources)} source(s), budget {budget:,} rows")
        assembled = []
        densities = []
        for (tag, files, elo), size, want in zip(sources, sizes, quota):
            gen = f"generator {elo:+.1f} Elo" if elo is not None else "generator n/a"
            via = "" if not any(str(f).endswith("corpus.tsv.gz") for f in files) \
                  else "  [assembled corpus, not raw dumps]"
            if via:
                assembled.append(tag)
            log(f"  {tag:<24} {want:>12,} of {size:>12,} rows "
                f"({100.0 * want / max(size, 1):5.1f}%)  {gen}{via}")
            densities.append((tag, want / max(size, 1)))
        # The sampling density IS the per-game weight, since rows-per-game is near
        # constant across legs.  A wide spread means some generator vintages carry
        # several times the weight of others per game -- which under the default
        # 'source' split lands on the FRESHEST leg when it is the largest.
        if len(densities) > 1:
            lo = min(d for _, d in densities)
            hi = max(d for _, d in densities)
            if lo > 0 and hi / lo >= 1.5:
                worst = min(densities, key=lambda x: x[1])[0]
                best = max(densities, key=lambda x: x[1])[0]
                log(f"NOTE: --corpus-weight {args.corpus_weight} gives {best} "
                    f"{hi / lo:.1f}x the per-game weight of {worst}.  Use "
                    f"--corpus-weight game to weight every game equally instead")
        # An assembled corpus.tsv.gz from a leg that used --corpus-window is itself a
        # mixture of older legs, so drawing it AND those legs double-counts them: the
        # duplicate rows are deduped, but the quotas are set before dedup (budget
        # under-delivers) and the re-weighting costs the game diversity A1 valued at
        # ~45 Elo.  Only legs predating the keep-dumps change hit this.
        #
        # Warn only on an ACTUAL overlap: read each assembly's own sidecar and check
        # whether any other source in this window is inside it.  An assembly of
        # strictly older legs alongside newer raw dumps is exactly the configuration
        # that maximises distinct games with no duplication, and must not be flagged
        # — a warning that cries wolf is one people learn to ignore.
        live = {t for t, _, _ in sources}
        for tag in assembled:
            try:
                with open(LEARN_DIR / f"{tag}_final.json") as f:
                    inner = {w.get("tag") for w in (json.load(f).get("corpus_window") or [])}
            except (OSError, ValueError):
                inner = set()
            # "this run" in a sidecar names THAT leg's own games, not the current
            # run's — same label, different games, so it is never an overlap.
            inner.discard("this run")
            dup = sorted((inner & live) - {tag, "this run"})
            if dup:
                log(f"WARNING: {tag} contributed its ASSEMBLED corpus, which already "
                    f"contains {', '.join(dup)} — those games are drawn twice.  Dedup "
                    f"removes the duplicate rows but the quotas are set before dedup, "
                    f"so the budget under-delivers.  Lower --corpus-window to exclude "
                    f"them")

        corpus_path = work / "corpus.tsv"
        log(f"assembling -> {corpus_path.name} "
            f"(axis={'game-ply' if game_ply_axis else 'legacy record-index'}, "
            f"dedup) ...")
        rows, gid_next, dropped, per_source = write_corpus(
            corpus_path, sources, sizes, quota, game_ply_axis, row_kind, quiet)
        log(f"{rows:,} positions assembled from {gid_next:,} distinct games "
            f"({dropped:,} duplicate rows dropped)")

        def trainer_cmd(rows):
            """The --batch-train invocation, run from <work>/train/ on ../corpus.tsv.
            Shared by the normal path and --assemble-only so the printed command is
            exactly the one train.py would have run."""
            cmd = ["./Leaf_vbt", "--batch-train", "../corpus.tsv",
                   "--bt-epochs", str(args.epochs), "--bt-out", args.tag,
                   "--bt-threads", str(args.bt_threads),
                   "--bt-lr", str(args.bt_lr), "--bt-lambda", str(args.bt_lambda),
                   "--bt-K", str(args.bt_K), "--bt-batch", str(args.bt_batch),
                   # Exact row count -> the trainer reserves once instead of growing the
                   # record vector by doubling.  The doubling peak (old + new buffer
                   # live simultaneously) is ~1.5x the final size and is what actually
                   # caps corpus size on a 30 GB box: ~16 GB of transient just to reach
                   # 190M rows.  Assembly counted the rows, so hand them over.
                   "--bt-max", str(rows),
                   "--bt-seed", "1000"]
            if args.bt_leaf_lambda is not None:
                cmd += ["--bt-leaf-lambda", str(args.bt_leaf_lambda)]
            if args.bt_td_lambda is not None:
                cmd += ["--bt-td-lambda", str(args.bt_td_lambda)]
            if args.bt_loss_gamma is not None:
                cmd += ["--bt-loss-gamma", str(args.bt_loss_gamma)]
            if args.bt_rows != "both":
                cmd += ["--bt-rows", args.bt_rows]
            return cmd

    # ---- Phase 5: offline consolidation (single threaded process) ---------
    tdir = work / "train"
    tdir.mkdir(exist_ok=True)
    shutil.copy2(bt_bin, tdir / "Leaf_vbt")
    shutil.copy2(net_path, tdir / args.net)
    shutil.copy2(live_td, tdir / f"{netbase}.tdleaf.bin")
    if args.assemble_only:
        # The trainer is left to run as its own process: on a big window the
        # dedup set this process just built (~37 B/row) plus the trainer's
        # records (40 B/row) do not both fit in RAM.
        log(f"--assemble-only: corpus and trainer inputs ready in {tdir}; "
            f"run from there:")
        log("  " + " ".join(trainer_cmd(rows)) + " 2> train.log")
        return

    # Per-epoch rating binaries are single-use (needed only for their one
    # ladder match) and relocate here rather than living flat in learn/ —
    # run/ is a build-output step only, never an execution location (main_bk.dat
    # and other run/-only files must never reach a training/rating binary).
    epoch_bin_dir = work / "epoch_binaries"
    epoch_bin_dir.mkdir(exist_ok=True)

    def build_rating_binary(snap, ver):
        """Compile a TDLEAF-off inference binary Leaf_v<ver> for the net SNAP
        (a .nnue in tdir), then relocate both binary and net out of run/ into
        <tag>_work/epoch_binaries/ so the net resolves next to the binary and
        nothing lingers in run/.  Returns (binary_path, net_path, display_name):
        binary_path is the absolute path match.py should be given (it resolves
        absolute paths directly and derives each engine's own execution
        directory from os.path.dirname(exe), so each engine runs from its own
        directory); display_name is the bare
        Leaf_v<ver> for PGN filenames and log messages."""
        b = compile_binary(ver, snap.name, tdleaf=False, force=True)
        dest_bin = epoch_bin_dir / b.name
        dest_net = epoch_bin_dir / snap.name
        shutil.move(str(b), str(dest_bin))
        shutil.copy2(snap, dest_net)   # net resolves next to binary
        return dest_bin, dest_net, b.name

    # Pre-training baseline net = the net exactly as it enters offline
    # training: the post-online checkpoint when we generated games this run,
    # or the incoming live state under --skip-online.  Bake base .nnue + live
    # .tdleaf.bin (the trainer's own starting state, freshly copied into tdir
    # above) into a standalone net via the trainer binary's --write-nnue.
    # Used as the epoch-ladder opponent (--gauntlet-epochs) and/or saved to
    # learn/ as the permanent <tag>-tdleaf net (--gauntlet-tdleaf).  Done
    # before the trainer launches so the bake sees the untouched state and
    # doesn't contend with training for cores.
    ladder_opp_bin = ladder_opp_net = ladder_opp = None
    tdleaf_rate_bin = None
    if args.gauntlet_epochs or args.gauntlet_tdleaf or args.no_offline:
        pre_nnue = tdir / f"{args.tag}_pretrain.nnue"
        log(f"baking pre-offline-training baseline net -> {pre_nnue.name}")
        sh(["./Leaf_vbt", "--write-nnue", pre_nnue.name], cwd=tdir)
        if not pre_nnue.is_file():
            die(f"failed to bake pre-training baseline {pre_nnue}")
    if args.gauntlet_epochs and not args.no_offline:
        ladder_opp_bin, ladder_opp_net, ladder_opp = build_rating_binary(
            pre_nnue, f"{args.tag}-pretrain")
        log(f"epoch-ladder opponent: {ladder_opp} (net before offline training)")
    if args.gauntlet_tdleaf:
        # Permanent copy in learn/, mirroring the -final pair and the chain's
        # historical -tdleaf naming.  Compiled against its own .nnue name (the
        # -pretrain rating binary bakes the _pretrain.nnue filename, so it
        # can't simply be renamed).
        tdleaf_nnue = LEARN_DIR / f"{args.tag}-tdleaf.nnue"
        shutil.copy2(pre_nnue, tdleaf_nnue)
        tdleaf_rate_bin = compile_binary(f"{args.tag}-tdleaf",
                                         tdleaf_nnue.name,
                                         tdleaf=False, force=True)
        log(f"tdleaf-phase net saved: {tdleaf_nnue.name} + {tdleaf_rate_bin.name}")

    epoch_results = []
    if args.no_offline:
        log("--no-offline: promoting the post-online net as the final "
            "(no corpus, no offline training)")
    else:
        log(f"training: {args.bt_threads} threads x {args.epochs} epochs "
            f"(lr {args.bt_lr}, lambda {args.bt_lambda}, K {args.bt_K})")
        cmd = trainer_cmd(rows)
        logf = open(tdir / "train.log", "w")
        proc = subprocess.Popen(cmd, cwd=str(tdir),
                                stdout=subprocess.DEVNULL, stderr=logf)

        # Per-epoch ladder: rate each epoch snapshot as soon as its epoch's
        # training finishes, while the trainer keeps running.  The trainer writes
        # _epN.nnue then _epN.tdleaf.bin, so the .tdleaf.bin appearing means the
        # .nnue is complete.
        def rate_epoch(ep, opp_bin, opp_name):
            ver = f"{args.tag}-ep{ep}"
            bpath, npath, bname = build_rating_binary(
                tdir / f"{args.tag}_ep{ep}.nnue", ver)
            pgn = work / f"match_{ver}_vs_{opp_name.replace('Leaf_v', '')}.pgn"
            log(f"epoch ladder: epoch {ep} vs {opp_name} "
                f"({args.epoch_games} games at "
                f"{budget_label(args.epoch_depth, args.epoch_tc)})")
            sh(["python3", SCRIPT_DIR / "match.py", str(bpath), str(opp_bin),
                "-n", args.epoch_games, "-c", args.epoch_concurrency,
                *budget_args(args.epoch_depth, args.epoch_tc),
                "--openings", args.openings, "--fischer-random",
                "--pgn-out", pgn], cwd=LEARN_DIR)
            W, L, D, elo, err = pgn_score(pgn, ver)
            log(f"epoch ladder: epoch {ep}  W/L/D {W}/{L}/{D}  Elo {elo:+.0f} ± {err:.0f}")
            # single-use: prune this epoch's rating binary + net right after its match
            bpath.unlink(missing_ok=True)
            npath.unlink(missing_ok=True)
            return (W, L, D, elo, err)

        epoch_results = []
        if args.gauntlet_epochs:
            rated = 0
            while True:
                if rated < args.epochs and \
                        (tdir / f"{args.tag}_ep{rated + 1}.tdleaf.bin").exists():
                    rated += 1
                    # Freeze the trainer while the ladder match runs: the next
                    # epoch's training must not contend for cores with the games.
                    if proc.poll() is None:
                        proc.send_signal(signal.SIGSTOP)
                    try:
                        epoch_results.append(
                            (rated, rate_epoch(rated, ladder_opp_bin, ladder_opp)))
                    finally:
                        if proc.poll() is None:
                            proc.send_signal(signal.SIGCONT)
                    # Auto-decider hook: to stop a run that is going poorly,
                    # decide on epoch_results here, then proc.terminate() + break.
                    continue
                if proc.poll() is not None:
                    break
                time.sleep(10)
            rc = proc.wait()
            logf.close()
            if rc != 0:
                die(f"trainer process failed (rc={rc}) — see {tdir}/train.log")
            # Sweep snapshots that landed between the last check and process exit.
            while rated < args.epochs and \
                    (tdir / f"{args.tag}_ep{rated + 1}.tdleaf.bin").exists():
                rated += 1
                epoch_results.append(
                    (rated, rate_epoch(rated, ladder_opp_bin, ladder_opp)))
            # Pretrain baseline is only needed as the fixed ladder opponent —
            # prune it once the whole ladder is done with it.
            if ladder_opp_bin is not None:
                ladder_opp_bin.unlink(missing_ok=True)
                ladder_opp_net.unlink(missing_ok=True)
        else:
            rc = proc.wait()
            logf.close()
            if rc != 0:
                die(f"trainer process failed (rc={rc}) — see {tdir}/train.log")

    if epoch_results:
        print()
        for line in render_epoch_ladder(
                args.tag, ladder_opp, args.epoch_games,
                budget_label(args.epoch_depth, args.epoch_tc), epoch_results):
            print(line)
        print()

    # Choose the final net.  With the epoch ladder, promote the best epoch (max
    # Elo; ties → later epoch) — both gen-2 runs peaked at epoch 4 of 6, so the
    # last epoch is not automatically best.  Without the ladder, use the last
    # epoch.  Each snapshot is a complete net (single process, no merge needed).
    #
    # If NO epoch beats the pre-offline net on the ladder, keep the pre-offline
    # net instead (picked_epoch 0) unless --offline-accept-negative.  m260929-
    # 2e5g read ep1 -32.8 / ep2 -30.3 and the depth-8 anchor agreed (-15.7):
    # promoting the "best" epoch carried a loss into the next leg.
    offline_rejected = False
    best_ep = None
    if epoch_results:
        best_ep, (_, _, _, best_elo, _) = max(
            epoch_results, key=lambda r: (r[1][3], r[0]))
        if best_elo <= 0 and not args.offline_accept_negative:
            offline_rejected = True
            log(f"final = PRE-OFFLINE net: no epoch beat it on the ladder "
                f"(best epoch {best_ep}, Elo {best_elo:+.1f}) — offline phase "
                f"rejected (--offline-accept-negative to promote anyway)")
            pick_ep = 0
        else:
            log(f"final = epoch {best_ep} of {args.epochs} "
                f"(ladder best, Elo {best_elo:+.0f})")
            pick_ep = best_ep
    elif args.no_offline:
        pick_ep = 0
    else:
        pick_ep = args.epochs
    if offline_rejected or args.no_offline:
        # The trainer's untouched starting state and the baked pre-offline net.
        src_nnue = tdir / f"{args.tag}_pretrain.nnue"
        src_td   = tdir / f"{netbase}.tdleaf.bin"
    else:
        src_nnue = tdir / f"{args.tag}_ep{pick_ep}.nnue"
        src_td   = tdir / f"{args.tag}_ep{pick_ep}.tdleaf.bin"
    if not src_nnue.is_file() or not src_td.is_file():
        die(f"epoch {pick_ep} snapshot missing in {tdir} — see train.log")
    out_nnue = LEARN_DIR / f"{args.tag}_final.nnue"
    out_td   = LEARN_DIR / f"{args.tag}_final.tdleaf.bin"
    shutil.copy2(src_nnue, out_nnue)
    shutil.copy2(src_td, out_td)
    log(f"consolidated net: {out_nnue.name}  (seed for next iteration: {out_td.name})")

    # ---- Phase 6: gauntlet -------------------------------------------------
    # Resolved opponent list = --gauntlet-anchors (explicit, or inherited via
    # --continue) + Leaf_v<prev_tag>-final (auto, when chaining) + --gauntlet.
    gauntlet_list = list(args.gauntlet_anchors)
    if args.continue_tag:
        prev_final = f"Leaf_v{args.continue_tag}-final"
        if prev_final not in gauntlet_list:
            gauntlet_list.append(prev_final)
    for opp in args.gauntlet:
        if opp not in gauntlet_list:
            gauntlet_list.append(opp)

    # Always build Leaf_v<tag>-final (needed as the anchor opponent for any
    # future --continue chain, even if this run has nothing to gauntlet
    # against yet).  Built directly in learn/, where it runs.
    rate_bin = compile_binary(f"{args.tag}-final", out_nnue.name,
                              tdleaf=False, force=True)

    def run_matches(bin_name, label, opponents, games, depth, tc,
                    concurrency, kind="gauntlet", suffix=""):
        """Rate Leaf_v<label> (binary bin_name in learn/) against every
        opponent in OPPONENTS under one shared budget.  SUFFIX distinguishes
        PGNs when the same pairing is rated under two budgets.
        Returns [(opp, (W,L,D,elo,err)), ...]."""
        res = []
        for opp in opponents:
            if not (LEARN_DIR / opp).is_file():
                log(f"WARNING: opponent {opp} not found in learn/ — skipping")
                continue
            pgn = (work /
                   f"match_{label}_vs_{opp.replace('Leaf_v','')}{suffix}.pgn")
            log(f"{kind}: {label} vs {opp} ({games} games at "
                f"{budget_label(depth, tc)})")
            sh(["python3", SCRIPT_DIR / "match.py", bin_name, opp,
                "-n", games, "-c", concurrency,
                *budget_args(depth, tc),
                "--openings", args.openings, "--fischer-random",
                "--pgn-out", pgn], cwd=LEARN_DIR)
            res.append((opp, pgn_score(pgn, label)))
        return res

    def run_gauntlet(bin_name, label):
        """The final gauntlet: every opponent in gauntlet_list under the
        shared conditions (--gauntlet-games, --gauntlet-depth or --tc)."""
        return run_matches(bin_name, label, gauntlet_list,
                           args.gauntlet_games, args.gauntlet_depth, args.tc,
                           args.gauntlet_concurrency)

    results = []
    tdleaf_results = []
    tc_anchor_results = []
    if not gauntlet_list:
        log("no gauntlet opponents (--gauntlet/--gauntlet-anchors): "
            "skipping final gauntlet matches.")
    elif args.no_final_gauntlet:
        log("--no-final-gauntlet: skipping final gauntlet matches.")
    else:
        # The -tdleaf baseline first (when requested), then the final — same
        # opponents and conditions, so per-iteration deltas read directly
        # from one run.
        if tdleaf_rate_bin is not None:
            tdleaf_results = run_gauntlet(tdleaf_rate_bin.name,
                                          f"{args.tag}-tdleaf")
        if (offline_rejected or args.no_offline) and tdleaf_results:
            # Same net: the final's gauntlet IS the tdleaf gauntlet.
            log("final == tdleaf net (offline phase "
                f"{'skipped' if args.no_offline else 'rejected'}), reusing its "
                "gauntlet results")
            results = tdleaf_results
        else:
            results = run_gauntlet(rate_bin.name, f"{args.tag}-final")

        # Continuity leg: the fixed-depth gauntlet reports eval quality on a
        # compressed, depth-dependent scale that cannot be read against the
        # chain's recorded 3+0.05 ladder.  Rate <tag>-final against the
        # ANCHORS (not the whole gauntlet list) at --tc to keep that ladder
        # going — usually classic_eval, but whatever the anchors are, and all
        # of them if there are several.
        if args.gauntlet_depth and not args.no_tc_anchor:
            if args.gauntlet_anchors:
                tc_anchor_results = run_matches(
                    rate_bin.name, f"{args.tag}-final",
                    list(args.gauntlet_anchors), args.tc_anchor_games,
                    0, args.tc, 8, kind="tc-anchor", suffix="_tc")
            else:
                log("--gauntlet-depth with no --gauntlet-anchors: "
                    "no TC continuity match to run.")

        gb = budget_label(args.gauntlet_depth, args.tc)
        print()
        if tdleaf_results:
            for line in render_gauntlet(tdleaf_rate_bin.name, tdleaf_results,
                                        gb):
                print(line)
            print()
        for line in render_gauntlet(rate_bin.name, results, gb):
            print(line)
        print()
        if tc_anchor_results:
            for line in render_gauntlet(rate_bin.name, tc_anchor_results,
                                        args.tc, kind="TC anchor"):
                print(line)
            print()

    # ---- persisted log: append the tables that were only ever on stdout ---
    with open(tdir / "train.log", "a") as f:
        gb = budget_label(args.gauntlet_depth, args.tc)
        if epoch_results:
            f.write("\n" + "\n".join(render_epoch_ladder(
                args.tag, ladder_opp, args.epoch_games,
                budget_label(args.epoch_depth, args.epoch_tc),
                epoch_results)) + "\n")
        if tdleaf_results:
            f.write("\n" + "\n".join(render_gauntlet(
                tdleaf_rate_bin.name, tdleaf_results, gb)) + "\n")
        if results:
            f.write("\n" + "\n".join(render_gauntlet(
                rate_bin.name, results, gb)) + "\n")
        if tc_anchor_results:
            f.write("\n" + "\n".join(render_gauntlet(
                rate_bin.name, tc_anchor_results, args.tc,
                kind="TC anchor")) + "\n")

    # ---- sidecar: the self-describing handoff unit for --continue ---------
    games_this_iter = 0 if args.skip_online else args.games
    cumulative_games = games_this_iter + (
        continue_json["cumulative_games"] if continue_json else 0)
    sidecar = {
        "tag": args.tag,
        "net": args.net,
        "parent_tag": args.continue_tag,
        "date": time.strftime("%Y-%m-%d"),
        "games_this_iter": games_this_iter,
        "cumulative_games": cumulative_games,
        "gen_mode": ("consolidation" if args.consolidate else
                     "skip-online" if args.skip_online else "actor-learner"),
        "consolidate_window": args.consolidate or None,
        "depth": args.depth,
        "nodes": args.nodes,
        "eval_noise": args.eval_noise,
        "psqt_noise": args.psqt_noise,
        "psqt_opponent": args.psqt_opponent if args.psqt_noise > 0 else None,
        "lr_scale": args.lr_scale,
        "lr_scale_source": lr_scale_source,
        "lr_sched": args.lr_sched,
        "lr_scale_end": lr_scale_end,
        "lr_sched_cuts": lr_sched_cuts,
        "lr_sched_r2": lr_sched_r2,
        "sparse_snr": args.sparse_snr,
        "sparse_agree": args.sparse_agree,
        "sparse_agree_min": args.sparse_agree_min,
        "sparse_z": args.sparse_z,
        "sparse_shrink": args.sparse_shrink,
        "seed": (args.seed if args.seed is not None
                 else zlib.crc32(args.tag.encode()) & 0x7FFFFFFF),
        "opt_reset": args.opt_reset,
        "grad_norm": args.grad_norm,
        "epochs": 0 if args.no_offline else args.epochs,
        "picked_epoch": pick_ep,
        "offline_rejected": offline_rejected,
        "offline_skipped": args.no_offline,
        "bt_lr": args.bt_lr,
        "bt_lambda": args.bt_lambda,
        "bt_K": args.bt_K,
        "bt_td_lambda": args.bt_td_lambda,
        "bt_rows": args.bt_rows,
        "bt_quiet_cp": args.bt_quiet_cp,
        "bt_quiet_pv": args.bt_quiet_pv,
        "bt_quiet_pv_cap": args.bt_quiet_pv_cap,
        "bt_rescore": args.bt_rescore,
        "corpus_rows": rows,
        "corpus_weight": args.corpus_weight,
        "corpus_games": gid_next,
        "corpus_window": [
            {"tag": tag, "rows_used": used, "rows_avail": size,
             "generator_elo": elo}
            for (tag, _, elo), size, used in zip(sources, sizes, per_source)
        ],
        "gauntlet_anchors": args.gauntlet_anchors,
        # Measurement conditions.  An Elo is only comparable against another
        # measured the same way, so every rating in this sidecar carries the
        # budget it was taken under.
        "rating_conditions": {
            "gauntlet_depth": args.gauntlet_depth,
            "gauntlet_tc": None if args.gauntlet_depth else args.tc,
            "gauntlet_games": args.gauntlet_games,
            "gauntlet_concurrency": args.gauntlet_concurrency,
            "epoch_depth": args.epoch_depth,
            "epoch_tc": None if args.epoch_depth else args.epoch_tc,
            "epoch_games": args.epoch_games,
            "epoch_concurrency": args.epoch_concurrency,
            "tc_anchor_tc": args.tc if tc_anchor_results else None,
            "tc_anchor_games": (args.tc_anchor_games if tc_anchor_results
                                else None),
            "openings": args.openings,
        },
        "tc_anchor_gauntlet": [
            {"opponent": opp, "W": W, "L": L, "D": D, "elo": elo, "err": err}
            for opp, (W, L, D, elo, err) in tc_anchor_results
        ],
        "epoch_ladder": [
            {"epoch": ep, "W": W, "L": L, "D": D, "elo": elo, "err": err}
            for ep, (W, L, D, elo, err) in epoch_results
        ],
        "tdleaf_gauntlet": [
            {"opponent": opp, "W": W, "L": L, "D": D, "elo": elo, "err": err}
            for opp, (W, L, D, elo, err) in tdleaf_results
        ],
        "final_gauntlet": [
            {"opponent": opp, "W": W, "L": L, "D": D, "elo": elo, "err": err}
            for opp, (W, L, D, elo, err) in results
        ],
    }
    sidecar_path = LEARN_DIR / f"{args.tag}_final.json"
    with open(sidecar_path, "w") as f:
        json.dump(sidecar, f, indent=2)
    log(f"cumulative games for this net: {cumulative_games:,} "
        f"(this iteration: {games_this_iter:,}) -> {sidecar_path.name}")

    # ---- end-of-run archive pruning (only on success, unless --keep-work) -
    if not args.keep_work:
        prune_work_dir(work, tdir, epoch_bin_dir, args.tag, pick_ep or best_ep,
                       args.keep_epoch_states)
        for stray in (LEARN_DIR / f"{netbase}.tdleaf.bin-pre{args.tag}",
                      LEARN_DIR / f"{netbase}.tdleaf.bin-{args.tag}-online"):
            if stray.is_file():
                stray.unlink()

    log("iteration complete.")


if __name__ == "__main__":
    main()
