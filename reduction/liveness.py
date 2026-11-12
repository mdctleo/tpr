"""
Recover node liveness (process exit, last file unlink) for LogGC from PIDSMaker's sources.

PIDSMaker's graph artifacts carry neither signal: EVENT_EXIT has no predicate object so the
loader never stores it (dataset_preprocessing/darpa_tc/create_database_e3.py), and
EVENT_UNLINK is stored in Postgres but excluded from graphs by the rel2id allowlist. This
module reads them back without touching the graph format:

- file_unlink : one query over event_table (last EVENT_UNLINK per file index_id);
- process_exit: a scan of the raw DARPA CDM JSON for EVENT_EXIT records, joined to index_id
  through subject_node_table.node_uuid (the raw CDM UUID is stored verbatim).

Used by scripts/reduce_graphs_faust.py when --technique loggc is selected. Read-only.
"""

import glob
import importlib.util
import os
import re
import time
from typing import Dict, List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILELIST_PATH = os.path.join(REPO_ROOT, "dataset_preprocessing", "darpa_tc", "filelist.py")

# Same patterns as the database loader (create_database_e3.py, store_event).
EVENT_MARKER = '{"datum":{"com.bbn.tc.schema.avro.cdm18.Event"'
EXIT_MARKER = '"type":"EVENT_EXIT"'
TYPE_RE = re.compile('"type":"(.*?)"')
SUBJECT_RE = re.compile('"subject":{"com.bbn.tc.schema.avro.cdm18.UUID":"(.*?)"')
TIMESTAMP_RE = re.compile('"timestampNanos":(.*?),')

UNLINK_SQL = """
    select dst_index_id, max(timestamp_rec)
    from event_table
    where operation = 'EVENT_UNLINK'
    group by dst_index_id;
"""
SUBJECT_UUID_SQL = "select node_uuid, index_id from subject_node_table;"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def raw_files_for_dataset(dataset: str, raw_dir: str) -> List[str]:
    """Raw CDM JSON files for a dataset: the loader's filelist when it has one, else a glob."""
    spec = importlib.util.spec_from_file_location("darpa_filelist", FILELIST_PATH)
    filelist = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(filelist)
    names = filelist.get_filelist(dataset)
    if names:
        return [os.path.join(raw_dir, name) for name in names]
    pattern = os.path.join(raw_dir, f"*{dataset.lower().replace('_', '-')}*")
    files = sorted(p for p in glob.glob(pattern) if ".json" in os.path.basename(p))
    if not files:
        raise FileNotFoundError(f"No raw CDM JSON files for {dataset} under {raw_dir} ({pattern})")
    return files


def file_unlink_from_db(conn) -> Dict[int, int]:
    cur = conn.cursor()
    cur.execute(UNLINK_SQL)
    return {int(idx): int(ts) for idx, ts in cur.fetchall()}


def subject_uuid_to_index_id(conn) -> Dict[str, int]:
    cur = conn.cursor()
    cur.execute(SUBJECT_UUID_SQL)
    return {uuid: int(idx) for uuid, idx in cur.fetchall()}


def scan_exit_events(files: List[str]) -> Dict[str, int]:
    """Subject UUID -> timestampNanos of its (last) EVENT_EXIT record."""
    exits: Dict[str, int] = {}
    for path in files:
        _log(f"Scanning {path} for EVENT_EXIT")
        with open(path, "r") as f:
            for line in f:
                if EXIT_MARKER not in line or EVENT_MARKER not in line:
                    continue
                if TYPE_RE.findall(line)[0] != "EVENT_EXIT":
                    continue
                subject = SUBJECT_RE.findall(line)
                ts = TIMESTAMP_RE.findall(line)
                if not subject or not ts:
                    continue
                ts_ns = int(ts[0])
                prev = exits.get(subject[0])
                if prev is None or ts_ns > prev:
                    exits[subject[0]] = ts_ns
    return exits


def build_liveness(dataset: str, conn, raw_dir: str = "/data/", files: Optional[List[str]] = None) -> Dict:
    """
    Returns {'process_exit': {index_id: ts_ns}, 'file_unlink': {index_id: ts_ns}, 'metadata': {...}}.
    `files` overrides the raw file discovery (used by tests).
    """
    file_unlink = file_unlink_from_db(conn)
    _log(f"file_unlink: {len(file_unlink)} files with an EVENT_UNLINK")

    uuid2idx = subject_uuid_to_index_id(conn)
    files = files if files is not None else raw_files_for_dataset(dataset, raw_dir)
    exits_by_uuid = scan_exit_events(files)
    process_exit = {uuid2idx[u]: ts for u, ts in exits_by_uuid.items() if u in uuid2idx}
    unmatched = len(exits_by_uuid) - len(process_exit)
    _log(f"process_exit: {len(process_exit)} processes matched, {unmatched} exit UUIDs not in subject_node_table")

    return {
        "process_exit": process_exit,
        "file_unlink": file_unlink,
        "metadata": {
            "dataset": dataset,
            "raw_files": files,
            "exit_records": len(exits_by_uuid),
            "exit_unmatched_uuids": unmatched,
            "num_process_exit": len(process_exit),
            "num_file_unlink": len(file_unlink),
        },
    }
