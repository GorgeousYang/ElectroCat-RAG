from __future__ import annotations
import json
import os
import re
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..store.sqlite_store import Store
from ..retrieval.vector_index import VectorIndex
from ..retrieval.search import load_config

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("ELECTROCAT_INSTANCE", ROOT)).resolve()
LIB = HOME / "library"
PERSONAL = HOME / "personal" / "personal.sqlite"
WORK = HOME / "updates"
BASE = ROOT / "data"
_gate = threading.RLock()
_cache = {}


def current():
    pointer = LIB / "CURRENT"
    if not pointer.exists():
        return BASE
    name = pointer.read_text("utf8").strip()
    if name == "base":
        return BASE
    if not re.fullmatch(r"v[0-9a-f]{20}", name):
        raise RuntimeError("invalid CURRENT")
    directory = LIB / "versions" / name
    if not (directory / "release.json").is_file():
        raise RuntimeError("incomplete revision")
    return directory


def version(directory):
    return "base" if directory == BASE else directory.name


def connect_ro(path):
    con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=20)
    con.row_factory = sqlite3.Row
    return con


def join_personal(store, path):
    con = store.con
    con.execute("ATTACH DATABASE ? AS mine", (path.as_uri() + "?mode=ro",))
    con.execute("BEGIN")
    revision = con.execute("SELECT value FROM mine.settings WHERE key='revision'").fetchone()[0]
    con.execute("CREATE TEMP TABLE docs AS SELECT * FROM main.docs")
    con.execute("CREATE UNIQUE INDEX temp.doc_pk ON docs(id)")
    for doc in con.execute("SELECT * FROM mine.docs"):
        old = con.execute("SELECT * FROM temp.docs WHERE id=?", (doc["id"],)).fetchone()
        if old is None:
            con.execute("INSERT INTO temp.docs SELECT * FROM mine.docs WHERE id=?", (doc["id"],))
        else:
            files = list(dict.fromkeys(json.loads(old["si_files_json"] or "[]") + json.loads(doc["si_files_json"] or "[]")))
            info = json.loads(old["si_meta_json"] or "{}") | json.loads(doc["si_meta_json"] or "{}")
            con.execute("UPDATE temp.docs SET has_si=?,si_files_json=?,si_meta_json=?,has_dft=max(has_dft,?) WHERE id=?",
                        (int(bool(files)), json.dumps(files), json.dumps(info), doc["has_dft"], doc["id"]))
    con.execute("CREATE TEMP TABLE duplicates(id text primary key)")
    con.execute("INSERT INTO duplicates SELECT m.id FROM mine.chunks m WHERE EXISTS(SELECT 1 FROM main.chunks c WHERE c.id=m.id)")
    if con.execute("SELECT 1 FROM main.sqlite_master WHERE name='assets'").fetchone():
        con.execute("""INSERT OR IGNORE INTO duplicates SELECT c.id FROM mine.chunks c
          JOIN mine.assets p ON p.path=c.source_path JOIN main.assets a ON p.doc_id=a.doc_id AND p.textual=a.textual""")
    for table,field in (("chunks","id"), ("params","source_block_id")):
        con.execute(f"CREATE TEMP VIEW {table} AS SELECT * FROM main.{table} UNION ALL SELECT * FROM mine.{table} WHERE {field} NOT IN (SELECT id FROM duplicates)")
    con.execute("CREATE TEMP VIEW catalog AS SELECT * FROM main.catalog UNION ALL SELECT * FROM mine.catalog WHERE id NOT IN (SELECT id FROM main.catalog)")
    store.has_personal = True
    return revision


def index_for(store, directory, revision):
    key = (str(directory), revision)
    with _gate:
        if key in _cache:
            return _cache[key]
        cfg = load_config(ROOT)
        index = VectorIndex(ROOT, cfg)
        index.vec_path = directory / "vectors_fp16.npy"
        index.meta_path = directory / "vector_meta.json"
        previous = next(iter(_cache.values()), None)
        if previous:
            for attr in ("_embedder", "_embedder_tried", "_reranker", "_reranker_tried"):
                setattr(index, attr, getattr(previous, attr))
        if revision and index._ensure_vectors():
            rows = store.con.execute("""SELECT c.id,c.doc_id,c.is_si,d.is_preprint,d.has_dft,v.vec
                 FROM mine.embeddings v JOIN mine.chunks c ON c.id=v.id JOIN temp.docs d ON d.id=c.doc_id
                 WHERE c.id NOT IN (SELECT id FROM duplicates)""").fetchall()
            if rows:
                index._matrix = np.vstack([index._matrix, np.frombuffer(b"".join(row[5] for row in rows), dtype="<f2").reshape(len(rows),384)])
                index._chunk_ids = index._chunk_ids + [row[0] for row in rows]
                index._doc_id_list = index._doc_id_list + [row[1] for row in rows]
                index._doc_types = np.concatenate((index._doc_types, ["paper"] * len(rows)))
                for attr, pos in (("_is_si",2),("_is_preprint",3),("_has_dft",4)):
                    setattr(index,attr,np.concatenate((getattr(index,attr),np.asarray([r[pos] for r in rows],dtype=np.uint8))))
        _cache.clear()
        _cache[key] = index
        return index


def reader(include_personal=True, directory=None):
    directory = directory or current()
    store = Store(directory / "kb.sqlite", readonly=True)
    store.root_override = ROOT
    store.release = version(directory)
    store.has_personal = False
    try:
        revision = join_personal(store, PERSONAL) if include_personal and PERSONAL.exists() else ""
        store.index = index_for(store, directory, revision)
        store.con.execute("PRAGMA query_only=ON")
        return store
    except BaseException:
        store.con.close()
        raise


@contextmanager
def snapshot(include_personal=True, directory=None):
    store = reader(include_personal, directory)
    try:
        yield store
    finally:
        store.con.close()


def annotate(data, store):
    if isinstance(data, list):
        for item in data:
            annotate(item, store)
    elif isinstance(data, dict):
        path = str(data.get("path") or data.get("resolved_path") or data.get("source_path") or "").replace("\\","/")
        if path or data.get("block_id") or data.get("source_block_id"):
            personal = "/personal/objects/" in path or path.startswith("personal/objects/")
            if not personal and not path and store.has_personal:
                block = data.get("block_id") or data.get("source_block_id")
                personal = bool(block and store.con.execute("SELECT 1 FROM mine.chunks WHERE id=?", (block,)).fetchone())
            data["source_store"] = "personal" if personal else "main"
        for item in list(data.values()):
            if isinstance(item,(list,dict)):
                annotate(item,store)
    return data
