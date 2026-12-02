"""Tamper-evident audit log with secret redaction.

Every model call and tool call can be written as one JSON line. Each line
carries the SHA-256 of the previous one, so editing, deleting or reordering a
record breaks the chain and :func:`verify` reports where.

Records are redacted before they are written: values under credential-looking
keys, well-known key formats, and secrets embedded in URLs are replaced by
``[REDACTED]``; long strings are stored as a short excerpt plus their size and
hash.
"""

import hashlib
import json
import os
import re
import threading
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

REDACTED = "[REDACTED]"
GENESIS = "0" * 64

# Key names whose values are secrets. "*_tokens" counters are NOT secrets.
_SECRET_KEY = re.compile(
    r"(api[-_]?key|apikey|secret|password|passwd|authorization|credential|"
    r"private[-_]?key|access[-_]?token|refresh[-_]?token|bearer|cookie|"
    r"^token$|[-_]token$|^x-api-key$|^x-goog-api-key$)",
    re.IGNORECASE,
)
# Secret-shaped strings wherever they appear in text.
_SECRET_VALUE = re.compile(
    r"(sk-ant-[A-Za-z0-9_\-]{8,}|sk-[A-Za-z0-9_\-]{20,}|nvapi-[A-Za-z0-9_\-]{8,}|"
    r"AIza[0-9A-Za-z_\-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9\-]{10,}|"
    r"AKIA[0-9A-Z]{16}|Bearer\s+[A-Za-z0-9._\-]{16,}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----)",
    re.DOTALL,
)
_URL_USERINFO = re.compile(r"(?P<scheme>[a-zA-Z][a-zA-Z0-9+.\-]*://)[^/\s:@]+:[^/\s@]+@")
_URL_QUERY_SECRET = re.compile(
    r"(?P<key>[?&](?:api[-_]?key|key|token|access_token|secret|password|sig|signature)=)[^&\s#]+",
    re.IGNORECASE,
)


def redact_text(text: str) -> str:
    text = _SECRET_VALUE.sub(REDACTED, text)
    text = _URL_USERINFO.sub(lambda m: m.group("scheme") + REDACTED + "@", text)
    return _URL_QUERY_SECRET.sub(lambda m: m.group("key") + REDACTED, text)


def redact(value: Any, maxStringChars: int = 2000) -> Any:
    """A deep copy of ``value`` that is safe to write to disk."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            key = str(key)
            if _SECRET_KEY.search(key) and not key.lower().endswith("_tokens"):
                out[key] = REDACTED
            elif key == "data" and isinstance(item, str) and len(item) > 256:
                # Inline media (base64): keep its fingerprint, not the bytes.
                out[key] = {
                    "omitted": "inline data",
                    "chars": len(item),
                    "sha256": hashlib.sha256(item.encode("utf-8")).hexdigest(),
                }
            else:
                out[key] = redact(item, maxStringChars)
        return out
    if isinstance(value, (list, tuple)):
        return [redact(item, maxStringChars) for item in value]
    if isinstance(value, str):
        text = redact_text(value)
        if maxStringChars and len(text) > maxStringChars:
            return {
                "excerpt": text[:maxStringChars],
                "chars": len(text),
                "sha256": hashlib.sha256(value.encode("utf-8")).hexdigest(),
            }
        return text
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_text(str(value))


def _digest(record: dict) -> str:
    body = {k: v for k, v in record.items() if k != "hash"}
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AuditLog:
    """Append-only, hash-chained JSON-lines log.

    Reopening an existing file continues its chain. Safe to share between
    threads and between an agent's router and toolbox.
    """

    def __init__(self, path: str, maxStringChars: int = 2000, fsync: bool = False):
        self.path = str(path)
        self._maxStringChars = maxStringChars
        self._fsync = fsync
        self._lock = threading.Lock()
        self._context: Dict[str, Any] = {}
        directory = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(directory, exist_ok=True)
        self._seq, self._prev = self._tail()

    def _tail(self) -> Tuple[int, str]:
        if not os.path.exists(self.path):
            return 0, GENESIS
        last = None
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last = line
        if last is None:
            return 0, GENESIS
        try:
            record = json.loads(last)
            return int(record["seq"]), str(record["hash"])
        except (ValueError, KeyError, TypeError):
            raise ValueError(
                f"audit log {self.path} ends in a damaged record; "
                "run verify() and start a new file"
            )

    def bind(self, **context) -> None:
        """Fields added to every later record (e.g. session id). None removes."""
        for key, value in context.items():
            if value is None:
                self._context.pop(key, None)
            else:
                self._context[key] = value

    def record(self, event: dict) -> dict:
        """Redact and append one event. Returns the stored record."""
        body = redact(dict(self._context, **event), self._maxStringChars)
        with self._lock:
            self._seq += 1
            record = {
                "seq": self._seq,
                "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "prev_hash": self._prev,
            }
            record.update(body)
            record["hash"] = _digest(record)
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                if self._fsync:
                    f.flush()
                    os.fsync(f.fileno())
            self._prev = record["hash"]
            return record

    def verify(self) -> "AuditReport":
        return verify(self.path)


class AuditReport:
    def __init__(self, ok: bool, records: int, problems: List[str]):
        self.ok = ok
        self.records = records
        self.problems = problems

    def __bool__(self) -> bool:
        return self.ok

    def __repr__(self) -> str:
        state = "ok" if self.ok else "BROKEN"
        return f"AuditReport({state}, records={self.records}, problems={self.problems})"


def read(path: str) -> Iterable[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def verify(path: str) -> AuditReport:
    """Check the chain of an audit log file. Reports every broken record."""
    problems: List[str] = []
    prev, count = GENESIS, 0
    try:
        handle = open(path, "r", encoding="utf-8")
    except OSError as e:
        return AuditReport(False, 0, [f"cannot open: {e}"])
    with handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            count += 1
            try:
                record = json.loads(line)
            except ValueError:
                problems.append(f"line {number}: not valid JSON (truncated or edited)")
                prev = None
                continue
            if record.get("seq") != count:
                problems.append(
                    f"line {number}: seq {record.get('seq')} where {count} was expected "
                    "(a record was removed or reordered)"
                )
            if prev is not None and record.get("prev_hash") != prev:
                problems.append(f"line {number}: does not follow the previous record")
            if record.get("hash") != _digest(record):
                problems.append(f"line {number}: content does not match its hash")
            prev = record.get("hash")
    return AuditReport(not problems, count, problems)
