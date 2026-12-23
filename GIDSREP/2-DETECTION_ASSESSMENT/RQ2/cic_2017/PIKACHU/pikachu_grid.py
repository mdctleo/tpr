#!/usr/bin/env python3
"""
pikachu_grid.py
===============
The PIKACHU experiment grid, mirroring EULER's gids_n50.sh / gids_n50_temporal.sh / gids_n50_cpr.sh:
44 configurations x 50 seeds = 2,200 runs (array index = config * 50 + seed).

Graphs (each gets ONE frozen embedding, see PIKACHU_CHANGES.md):
    base  cic_20.csv          unreduced
    red   cic_20_red.csv      global first-occurrence dedup (PIKACHU's BASE+RED graph)
    cpr   cic_20_cpr.csv      FAuST CPR (Algorithm 3), EULER's rule

Feature files (produced by prepare_pikachu.sh, names in FEATURE_FILES):
    base:  tdf_b{5,10,100}_base.pkl, hist{5,10,100,200,500,1000}_base.pkl, q{...}_base.pkl
    cpr:   tdf_post_b100_cpr.pkl (fit on the CPR-reduced training rows),
           tdf_pre_b100_cpr.pkl  (Algorithm 1: unreduced training events of the edges CPR keeps),
           hist100_cpr.pkl, q100_cpr.pkl, red_cpr.pkl

Usage:
    python pikachu_grid.py list                 # table of configs with their array indices
    python pikachu_grid.py resolve IDX          # shell assignments for array index IDX
    python pikachu_grid.py indices NAME...      # SLURM array ranges; NAME = config, family:main|temporal|cpr, or all
    python pikachu_grid.py status RUNS_DIR      # ok / failed / missing runs per config, and the indices to resubmit
    python pikachu_grid.py features             # feature files needed, one per line
    python pikachu_grid.py graphs               # graph names, one per line
"""
import sys

N_SEEDS = 50
DIM = 100  # PIKACHU embedding dimension (main.py -k / run_pikachu_experiments.sh DIM=100)

# (name, family, graph, feature file or None, feature mode, feature dim used by the detector,
#  orig_view (score the original test flows, removed = not flagged))
_CONFIGS = []


def _add(name, family, graph, feat, mode, dim, orig_view):
    _CONFIGS.append(dict(name=name, family=family, graph=graph, feature=feat, mode=mode,
                         dim=dim, orig_view=orig_view))


_add("base", "main", "base", None, None, 0, False)
_add("red", "main", "red", None, None, 0, True)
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
_add("cpr_hist100", "cpr", "cpr", "hist100_cpr.pkl", "hist", 100, True)
_add("cpr_q100", "cpr", "cpr", "q100_cpr.pkl", "quantiles", 101, True)
_add("cpr_red", "cpr", "cpr", "red_cpr.pkl", "red", 3, True)
_add("cpr_tdf_pre_b100_d100", "cpr", "cpr", "tdf_pre_b100_cpr.pkl", "tdf", 100, True)

CONFIGS = _CONFIGS

# How each feature file is built (pikachu_features.py): file -> (input csv, extra arguments)
FEATURE_SPECS = [(f"tdf_b{b}_base.pkl", "base", f"--mode tdf --bound {b}") for b in (5, 10, 100)]
FEATURE_SPECS += [(f"hist{k}_base.pkl", "base", f"--mode hist --bins {k}") for k in (5, 10, 100, 200, 500, 1000)]
FEATURE_SPECS += [(f"q{k}_base.pkl", "base", f"--mode quantiles --uniform {k}") for k in (5, 10, 100, 200, 500, 1000)]
FEATURE_SPECS += [
    ("tdf_post_b100_cpr.pkl", "cpr", "--mode tdf --bound 100"),                       # fitted after CPR
    ("tdf_pre_b100_cpr.pkl", "base", "--mode tdf --bound 100 --keep_keys_csv __CPR__"),   # Algorithm 1: before CPR
    ("hist100_cpr.pkl", "cpr", "--mode hist --bins 100"),
    ("q100_cpr.pkl", "cpr", "--mode quantiles --uniform 100"),
    ("red_cpr.pkl", "cpr", "--mode red"),
]
GRAPHS = ["base", "red", "cpr"]
GRAPH_CSV = {"base": "cic_20.csv", "red": "cic_20_red.csv", "cpr": "cic_20_cpr.csv"}
FEATURE_FILES = sorted({c["feature"] for c in CONFIGS if c["feature"]})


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


def run_status(runs_dir):
    import json
    import os
    rows, todo = [], []
    for i, c in enumerate(CONFIGS):
        ok = failed = missing = 0
        for seed in range(N_SEEDS):
            path = os.path.join(runs_dir, c["name"], f"seed{seed:02d}", "run.json")
            st = None
            if os.path.exists(path):
                try:
                    with open(path) as f:
                        st = json.load(f).get("status")
                except (OSError, ValueError):
                    st = "unreadable"
            if st == "ok":
                ok += 1
            else:
                todo.append(i * N_SEEDS + seed)
                if st is None:
                    missing += 1
                else:
                    failed += 1   # failed, still running, or unreadable
        rows.append((c["name"], ok, failed, missing))
    return rows, todo


def resolve(idx):
    if not 0 <= idx < len(CONFIGS) * N_SEEDS:
        raise SystemExit(f"index {idx} out of range 0..{len(CONFIGS) * N_SEEDS - 1}")
    return CONFIGS[idx // N_SEEDS], idx % N_SEEDS


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "list":
        print(f"{'#':>3} {'config':28} {'family':9} {'graph':6} {'feature':26} {'dim':>4} orig array")
        for i, c in enumerate(CONFIGS):
            print(f"{i:>3} {c['name']:28} {c['family']:9} {c['graph']:6} {str(c['feature']):26} "
                  f"{c['dim']:>4} {'yes' if c['orig_view'] else '   '} {i * N_SEEDS}-{i * N_SEEDS + N_SEEDS - 1}")
        print(f"\n{len(CONFIGS)} configs x {N_SEEDS} seeds = {len(CONFIGS) * N_SEEDS} runs "
              f"(array 0-{len(CONFIGS) * N_SEEDS - 1})")
    elif cmd == "resolve":
        c, seed = resolve(int(sys.argv[2]))
        print(f"CFG_NAME={c['name']}")
        print(f"CFG_GRAPH={c['graph']}")
        print(f"CFG_FEATURE={c['feature'] or ''}")
        print(f"CFG_MODE={c['mode'] or ''}")
        print(f"CFG_DIM={c['dim']}")
        print(f"CFG_ORIG_VIEW={'1' if c['orig_view'] else '0'}")
        print(f"CFG_SEED={seed}")
    elif cmd == "indices":
        if len(sys.argv) < 3:
            raise SystemExit("usage: pikachu_grid.py indices NAME... (config, family:main|temporal|cpr, all)")
        print(ranges(config_indices(sys.argv[2:])))
    elif cmd == "status":
        if len(sys.argv) < 3:
            raise SystemExit("usage: pikachu_grid.py status RUNS_DIR")
        rows, todo = run_status(sys.argv[2])
        print(f"{'config':28} {'ok':>4} {'failed':>6} {'missing':>7}")
        for name, ok, failed, missing in rows:
            print(f"{name:28} {ok:>4} {failed:>6} {missing:>7}")
        tot_ok = sum(r[1] for r in rows)
        print(f"\n{tot_ok} of {len(CONFIGS) * N_SEEDS} runs ok; {len(todo)} to (re)submit")
        print(f"indices: {ranges(todo) if todo else '(none)'}")
    elif cmd == "features":
        print("\n".join(FEATURE_FILES))
    elif cmd == "graphs":
        print("\n".join(GRAPHS))
    elif cmd == "feature_specs":
        for name, csv, extra in FEATURE_SPECS:
            print(f"{name}|{csv}|{extra}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
