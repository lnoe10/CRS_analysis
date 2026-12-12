"""Append-only provenance log: one JSON line per input, filter, join or output."""
import datetime as dt
import hashlib
import json
import os

from config import PROVENANCE_LOG


def _now():
    return dt.datetime.now().isoformat(timespec="seconds")


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def log(step, action, **fields):
    """Record a step. Typical fields: rows_before, rows_after, usd_before, usd_after, note."""
    PROVENANCE_LOG.parent.mkdir(parents=True, exist_ok=True)
    rec = {"time": _now(), "step": step, "action": action, **fields}
    with open(PROVENANCE_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    print(f"[{step}] {action}: " + ", ".join(f"{k}={v}" for k, v in fields.items()))


def log_input(step, path, **fields):
    st = os.stat(path)
    log(
        step,
        "input_file",
        file=str(path.name),
        bytes=st.st_size,
        modified=dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
        sha256=sha256(path),
        **fields,
    )
