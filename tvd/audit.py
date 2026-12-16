"""Append-only audit log. Each entry contains the hash of the previous one,
so editing or deleting an old line breaks the chain and verify() returns False."""
import hashlib
import json
import os
import time

GENESIS = "0" * 64


def _hash(entry):
    return hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()


class AuditLog:
    def __init__(self, path):
        self.path, self.prev = path, GENESIS
        if os.path.exists(path):
            lines = [l for l in open(path) if l.strip()]
            if lines:
                self.prev = json.loads(lines[-1])["hash"]

    def log(self, action, **details):
        entry = {"ts": time.time(), "action": action, "details": details, "prev": self.prev}
        entry["hash"] = _hash(entry)
        with open(self.path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        self.prev = entry["hash"]

    @staticmethod
    def verify(path):
        prev = GENESIS
        for line in open(path):
            if not line.strip():
                continue
            e = json.loads(line)
            h = e.pop("hash")
            if e["prev"] != prev or _hash(e) != h:
                return False
            prev = h
        return True
