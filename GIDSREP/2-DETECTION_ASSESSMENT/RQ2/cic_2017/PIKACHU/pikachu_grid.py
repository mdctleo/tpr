#!/usr/bin/env python3
"""
pikachu_grid.py
===============
The PIKACHU experiment grid, mirroring EULER's gids_n50.sh / gids_n50_temporal.sh / gids_n50_cpr.sh:
45 configurations x 50 seeds = 2,250 runs (grid index = config * 50 + seed).

Paradigm: a reduction technique produces the graph PIKACHU trains and scores on. Every per-edge feature
is computed from the ORIGINAL graph (cic_20.csv, Monday training flows, every directed pair) and attached
to that graph's edges, so the feature carries the timing the reduction dropped. CPR keeps at least the
first flow of every pair, so the original-graph feature files cover every pair of the CPR graph.

Graphs (each gets ONE frozen embedding, see PIKACHU_CHANGES.md):
    base  cic_20.csv          original, unreduced
    cpr   cic_20_cpr.csv      FAuST CPR (Algorithm 3), EULER's rule

Feature files (produced by 01_prepare.sh, names in FEATURE_FILES), all computed from cic_20.csv:
    tdf_b{5,10,100}_base.pkl, hist{5,10,100,200,500,1000}_base.pkl, q{...}_base.pkl, red_base.pkl
    tdf_pre_b100_cpr.pkl   the same fit as tdf_b100_base.pkl, restricted to the pairs of the CPR log
                           (Algorithm 1, where the restriction keeps every pair)
    tdf_post_b100_cpr.pkl  fit on the CPR-reduced training rows (kept for completeness, the one
                           feature of the grid computed after the reduction)

Configs: base, base_red (Base+Red: original graph + (first, last, count) of the original graph),
tdf_b*_d*, hist*, q* on the original graph. cpr_base, cpr_tdf_pre, cpr_tdf_post, cpr_hist100, cpr_q100,
cpr_red on the CPR graph with the original-graph features. tdf_split_b100_d100: the original graph
with two TDF files, tdf_b100_base.pkl for the training rows and tdf_b100_base_test.pkl (fitted on
the scored snapshots, pikachu_features.py --rows test) for the scored flows (`feature_test`).

Runs: 50 seeds per config, 10 consecutive seeds of one config per 03_detect.sh array task (225 tasks,
jobs/common.sh). Every run records three metric views (pikachu_scoring.py): reduced (scored flows only),
orig (all original test flows, removed = not flagged) and inherited (removed flows take the verdict of the
kept flow CPR merged them into). Run status and the tasks to resubmit: grid_status in jobs/common.sh,
printed by 04_summary.sh.

Usage:
    python pikachu_grid.py list                 # table of configs with their grid indices
    python pikachu_grid.py resolve IDX          # shell assignments for grid index IDX
    python pikachu_grid.py indices NAME...      # SLURM array ranges; NAME = config, family:main|temporal|cpr, or all
    python pikachu_grid.py features             # feature files needed, one per line
    python pikachu_grid.py feature_of NAME      # the feature file of config NAME ("" if none)
    python pikachu_grid.py graphs               # graph names, one per line
"""
import sys

N_SEEDS = 50
DIM = 100  # PIKACHU embedding dimension (main.py -k / run_pikachu_experiments.sh DIM=100)

# (name, family, graph, feature file or None, feature mode, feature dim used by the detector,
#  orig_view (score the original test flows, removed = not flagged),
#  feature_test: feature file read for the scored flows instead of `feature` (None = same file))
_CONFIGS = []


def _add(name, family, graph, feat, mode, dim, orig_view, feature_test=None):
    _CONFIGS.append(dict(name=name, family=family, graph=graph, feature=feat, mode=mode,
                         dim=dim, orig_view=orig_view, feature_test=feature_test))


_add("base", "main", "base", None, None, 0, False)
_add("base_red", "main", "base", "red_base.pkl", "red", 3, False)
for b in (5, 10, 100):
    for d in (20, 40, 60, 80, 100, 200, 500, 1000):
        _add(f"tdf_b{b}_d{d}", "main", "base", f"tdf_b{b}_base.pkl", "tdf", d, False)
for k in (5, 10, 100, 200, 500, 1000):
    _add(f"hist{k}", "temporal", "base", f"hist{k}_base.pkl", "hist", k, False)
for k in (5, 10, 100, 200, 500, 1000):
    _add(f"q{k}", "temporal", "base", f"q{k}_base.pkl", "quantiles", k + 1, False)
# CPR family: same six configs as EULER's gids_n50_cpr.sh
_add("cpr_base", "cpr", "cpr", None, None, 0, True)
_add("cpr_tdf_post_b100_d100", "cpr", "cpr", "tdf_post_b100_cpr.pkl", "tdf", 100, True)
_add("cpr_hist100", "cpr", "cpr", "hist100_base.pkl", "hist", 100, True)
_add("cpr_q100", "cpr", "cpr", "q100_base.pkl", "quantiles", 101, True)
_add("cpr_red", "cpr", "cpr", "red_base.pkl", "red", 3, True)
_add("cpr_tdf_pre_b100_d100", "cpr", "cpr", "tdf_pre_b100_cpr.pkl", "tdf", 100, True)
# TDF fitted on each period's own snapshots: Monday fit for the training rows, test-period fit for the scored flows
_add("tdf_split_b100_d100", "main", "base", "tdf_b100_base.pkl", "tdf", 100, False, feature_test="tdf_b100_base_test.pkl")

CONFIGS = _CONFIGS

# How each feature file is built (pikachu_features.py): file -> (input csv, extra arguments)
FEATURE_SPECS = [(f"tdf_b{b}_base.pkl", "base", f"--mode tdf --bound {b}") for b in (5, 10, 100)]
FEATURE_SPECS += [(f"hist{k}_base.pkl", "base", f"--mode hist --bins {k}") for k in (5, 10, 100, 200, 500, 1000)]
FEATURE_SPECS += [(f"q{k}_base.pkl", "base", f"--mode quantiles --uniform {k}") for k in (5, 10, 100, 200, 500, 1000)]
FEATURE_SPECS += [
    ("red_base.pkl", "base", "--mode red"),
    ("tdf_post_b100_cpr.pkl", "cpr", "--mode tdf --bound 100"),                       # fitted after CPR
    ("tdf_pre_b100_cpr.pkl", "base", "--mode tdf --bound 100 --keep_keys_csv __CPR__"),   # Algorithm 1: before CPR
    ("tdf_b100_base_test.pkl", "base", "--mode tdf --bound 100 --rows test"),               # fitted on the scored snapshots
]
GRAPHS = ["base", "cpr"]
GRAPH_CSV = {"base": "cic_20.csv", "cpr": "cic_20_cpr.csv"}
FEATURE_FILES = sorted({c["feature"] for c in CONFIGS if c["feature"]} | {c["feature_test"] for c in CONFIGS if c["feature_test"]})


def ranges(idx):
    """[0,1,2,5,7,8] -> '0-2,5,7-8' (SLURM --array syntax)."""
    idx = sorted(set(idx))
    out, i = [], 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and idx[j + 1] == idx[j] + 1:
            j += 1
        out.append(str(idx[i]) if i == j else f"{idx[i]}-{idx[j]}")
        i = j + 1
    return ",".join(out)


def config_indices(names):
    pos = {c["name"]: i for i, c in enumerate(CONFIGS)}
    sel = []
    for n in names:
        if n == "all":
            sel += range(len(CONFIGS))
        elif n.startswith("family:"):
            fam = n.split(":", 1)[1]
            hit = [i for i, c in enumerate(CONFIGS) if c["family"] == fam]
            if not hit:
                raise SystemExit(f"unknown family {fam!r} (main, temporal, cpr)")
            sel += hit
        elif n in pos:
            sel.append(pos[n])
        else:
            raise SystemExit(f"unknown config {n!r}; see 'python pikachu_grid.py list'")
    return [i * N_SEEDS + s for i in sorted(set(sel)) for s in range(N_SEEDS)]


def resolve(idx):
    if not 0 <= idx < len(CONFIGS) * N_SEEDS:
        raise SystemExit(f"index {idx} out of range 0..{len(CONFIGS) * N_SEEDS - 1}")
    return CONFIGS[idx // N_SEEDS], idx % N_SEEDS


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "list":
        print(f"{'#':>3} {'config':28} {'family':9} {'graph':6} {'feature':26} {'dim':>4} orig array  feature_test")
        for i, c in enumerate(CONFIGS):
            print(f"{i:>3} {c['name']:28} {c['family']:9} {c['graph']:6} {str(c['feature']):26} "
                  f"{c['dim']:>4} {'yes' if c['orig_view'] else '   '} {i * N_SEEDS}-{i * N_SEEDS + N_SEEDS - 1}"
                  f"  {c['feature_test'] or ''}")
        print(f"\n{len(CONFIGS)} configs x {N_SEEDS} seeds = {len(CONFIGS) * N_SEEDS} runs "
              f"(array 0-{len(CONFIGS) * N_SEEDS - 1})")
    elif cmd == "resolve":
        c, seed = resolve(int(sys.argv[2]))
        print(f"CFG_NAME={c['name']}")
        print(f"CFG_GRAPH={c['graph']}")
        print(f"CFG_FEATURE={c['feature'] or ''}")
        print(f"CFG_FEATURE_TEST={c['feature_test'] or ''}")
        print(f"CFG_MODE={c['mode'] or ''}")
        print(f"CFG_DIM={c['dim']}")
        print(f"CFG_ORIG_VIEW={'1' if c['orig_view'] else '0'}")
        print(f"CFG_SEED={seed}")
    elif cmd == "indices":
        if len(sys.argv) < 3:
            raise SystemExit("usage: pikachu_grid.py indices NAME... (config, family:main|temporal|cpr, all)")
        print(ranges(config_indices(sys.argv[2:])))
    elif cmd == "features":
        print("\n".join(FEATURE_FILES))
    elif cmd == "feature_of":
        if len(sys.argv) < 3:
            raise SystemExit("usage: pikachu_grid.py feature_of CONFIG")
        hit = [c for c in CONFIGS if c["name"] == sys.argv[2]]
        if not hit:
            raise SystemExit(f"unknown config {sys.argv[2]!r}")
        print(hit[0]["feature"] or "")
    elif cmd == "graphs":
        print("\n".join(GRAPHS))
    elif cmd == "feature_specs":
        for name, csv, extra in FEATURE_SPECS:
            print(f"{name}|{csv}|{extra}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
