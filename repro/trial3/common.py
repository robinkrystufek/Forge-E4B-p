"""Portable file identities and frozen showcase configuration."""
import hashlib
import json
import os
import tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "selection.json").read_text(encoding="utf-8"))
CODES = json.loads((HERE / "codebook.json").read_text(encoding="utf-8"))

def filehash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]

def write_once(path, value, *, jsonl=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = ("".join(json.dumps(r, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n" for r in value)
            if jsonl else json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("immutable artifact mismatch: " + str(path))
        return
    fd, tmp = tempfile.mkstemp(prefix=".pending-",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        # Hard-link publication fails rather than replacing an existing artifact.
        try:
            os.link(tmp,path)
        except FileExistsError:
            if path.read_bytes()!=data: raise
    finally:
        Path(tmp).unlink(missing_ok=True)
