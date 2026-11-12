# Graph reduction: CPR and LogGC

This folder contains Python ports of two log-reduction techniques from FAuST.
They run on the window graphs that PIDSMaker writes during its construction
stage and produce a reduced copy. The rest of the PIDSMaker pipeline then runs
on the reduced graphs with no code changes.

## What the two techniques do

- **CPR** removes repeated read or write events between the same process and
  the same file or socket when nothing new happened in between. It only removes
  edges. It needs no extra data.
- **LogGC** removes processes that exited without affecting anything still
  alive, and temporary files that were deleted. It removes nodes and their
  edges. It needs to know when each process exited and when each file was
  deleted. PIDSMaker's graphs do not store this, so it is recovered from the
  Postgres database (file deletes) and the raw DARPA JSON (process exits).

Both techniques work one time window at a time, matching how FAuST resets its
state per epoch.

## Files

| File | Purpose |
| --- | --- |
| `reduction/faust_filters.py` | The two filters. Takes the edges of one window as numpy arrays, returns a keep mask and statistics. |
| `reduction/liveness.py` | Recovers process exit and file delete times for LogGC. Read-only on the database and raw files. |
| `scripts/reduce_graphs_faust.py` | Driver. Reads PIDSMaker's construction output, applies one technique to every window, writes the reduced copy. |
| `reduction/tests/` | Unit tests for all three files. |

## How to use it

1. Run PIDSMaker's construction stage as usual so the window graphs exist under
   `<artifacts_dir>/construction/<DATASET>/construction/<hash>/`.

2. Run the reducer. It picks the most recently modified hash directory and
   writes the reduced copy under a new root with the same layout.

   ```sh
   # CPR
   python scripts/reduce_graphs_faust.py CADETS_E3 --technique cpr \
       --artifacts_dir ./artifacts --output_dir ./artifacts_cpr

   # LogGC (needs the dataset's Postgres database and the raw DARPA JSON)
   python scripts/reduce_graphs_faust.py CADETS_E3 --technique loggc \
       --artifacts_dir ./artifacts --output_dir ./artifacts_loggc \
       --raw_dir /data/ --database_host postgres
   ```

   The database flags (`--database_host`, `--database_user`,
   `--database_password`, `--database_port`) have the same defaults as
   PIDSMaker. `--splits` limits the run to some of `train`, `val`, `test`.
   The input tree is never modified.
   The run stops with an error if the output directory already exists or if a
   technique would leave a window with no edges at all.

3. Point PIDSMaker at the reduced root. Only the construction stage has a
   done marker there, so PIDSMaker reuses the reduced graphs and runs every
   later stage itself.

   ```sh
   python pidsmaker/main.py <model> CADETS_E3 --artifact_dir ./artifacts_cpr/ --construction.fuse_edge=False
   ```

   The construction flags must match the run that built the original graphs,
   because they feed into the hash directory name.

## What the reducer writes

Inside `<output_dir>/construction/<DATASET>/construction/<hash>/`:

- `nx/graph_<day>/<window>`: the reduced graphs, same file names as the input.
- `indexid2msg/indexid2msg.pkl` and `split2nodes.pkl`: node dictionaries
  filtered to the surviving nodes.
- `done.txt`: tells PIDSMaker the construction stage is complete.
- `reduction_summary.json`: which hash directory was used, and per-split
  counts: edges in, edges kept, percent removed, removed edges per type, and
  nodes before and after.
- `removed_nodes_<split>.pt`: ids of nodes that no longer appear in any graph
  of that split. LogGC removes nodes directly. CPR removes only edges, but a
  node whose every edge was removed disappears too.
- `liveness.pt`: cached exit and delete times (LogGC only). Delete it to force
  a rebuild.
