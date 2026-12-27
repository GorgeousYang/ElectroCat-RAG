from __future__ import annotations
from contextlib import contextmanager
import json
import os
import shutil
import sqlite3
import re
import uuid
from pathlib import Path
import numpy as np

from .ingestion import sha, encode, encoded_input, ingest
from .runtime import LIB, BASE, HOME, WORK, current, version, connect_ro, snapshot

INDEX = ("kb.sqlite","vectors_fp16.npy","vector_meta.json")
FIELDS = ("chunk_ids","doc_ids","doc_types","is_si","is_preprint","has_dft")


def atomic(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name("."+uuid.uuid4().hex+".tmp")
    try:
        with tmp.open("w",encoding="utf8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def dump(path,data):
    atomic(path,json.dumps(data,ensure_ascii=False,indent=2))


@contextmanager
def locked(name):
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/(name+".lock")).open("a+b") as f:
        f.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("busy: "+name) from exc
        yield


def inventory(db):
    return {row[0]:tuple(row) for row in db.execute("""SELECT c.id,c.doc_id,d.doc_type,c.is_si,d.is_preprint,d.has_dft
            FROM docs d JOIN chunks c ON c.doc_id=d.id WHERE d.is_canonical AND NOT c.is_reference""")}


def verify(db,folder,added=()):
    if db.execute("PRAGMA integrity_check").fetchone()[0]!="ok":
        raise ValueError("sqlite integrity")
    expected = {r[0] for r in db.execute("select c.id from chunks c join docs d on c.doc_id=d.id where d.is_canonical")}
    actual = [r[0] for r in db.execute("select chunk_id from chunks_fts")]
    if len(actual)!=len(expected) or set(actual)!=expected:
        raise ValueError("FTS coverage")
    if db.execute("select 1 from params p left join chunks c on p.source_block_id=c.id where c.id is null or p.doc_id<>c.doc_id limit 1").fetchone():
        raise ValueError("orphan parameter")
    meta = json.loads((folder/"vector_meta.json").read_text("utf8"))
    matrix = np.load(folder/"vectors_fp16.npy",allow_pickle=False)
    rows = inventory(db)
    if meta["model"]!="BAAI/bge-small-en-v1.5" or matrix.dtype!=np.float16 or matrix.shape!=(len(rows),384) or meta["count"]!=len(rows):
        raise ValueError("vector header")
    if any(len(meta[f])!=len(rows) for f in FIELDS) or set(meta["chunk_ids"])!=set(rows):
        raise ValueError("vector coverage")
    if any(rows[row[0]]!=row for row in zip(*(meta[f] for f in FIELDS))) or not np.isfinite(matrix).all():
        raise ValueError("vector metadata")
    for item in added:
        if item.get("block_id"):
            raw = HOME/item["path"]
            if not raw.is_file() or sha(raw)!=raw.stem:
                raise ValueError("broken link")
            chunks = db.execute("select chunk_index,instr(text,char(0)) from chunks where source_path=? and doc_id=? order by chunk_index",(item["path"],item["doc_id"])).fetchall()
            if not chunks or any(i!=r[0] or r[1] for i,r in enumerate(chunks)):
                raise ValueError("bad file-local sequence")
    if added:
        positions = {cid:i for i,cid in enumerate(meta["chunk_ids"])}
        checks = [i for i in (1000,20000,65000) if i<len(rows)]
        checks += [positions[r["block_id"]] for r in added if r.get("block_id")][:6]
        texts = [encoded_input(*db.execute("select d.title,c.section,c.text from chunks c join docs d on d.id=c.doc_id where c.id=?",(meta["chunk_ids"][idx],)).fetchone()) for idx in checks]
        if checks and np.min((encode(texts)*matrix[checks]).sum(axis=1))<.97:
            raise ValueError("encoder mismatch")
    return len(expected),len(rows)


def publish(entries):
    if not entries:
        return [],version(current())
    parent = current()
    name = "v"+uuid.uuid4().hex[:20]
    stage = LIB/"versions"/name
    if shutil.disk_usage(parent).free < sum((parent/f).stat().st_size for f in INDEX)*2:
        raise RuntimeError("insufficient space for staging")
    stage.mkdir(parents=True)
    for f in INDEX:
        shutil.copyfile(parent/f,stage/f)
    db = sqlite3.connect(stage/"kb.sqlite")
    db.row_factory = sqlite3.Row
    try:
        results,new = ingest(db,db,entries)
        if new:
            meta = json.loads((parent/INDEX[2]).read_text("utf8"))
            rows = inventory(db)
            ids = meta["chunk_ids"]+[chunk["id"] for chunks,_ in new for chunk in chunks]
            if len(set(ids))!=len(ids) or set(ids)!=set(rows):
                raise ValueError("invalid append")
            for pos,field in enumerate(FIELDS):
                meta[field] = [rows[cid][pos] for cid in ids]
            meta["count"]=len(ids)
            matrix=np.vstack([np.load(parent/INDEX[1],allow_pickle=False)]+[v for _,v in new])
            np.save(stage/INDEX[1],matrix,allow_pickle=False)
            atomic(stage/INDEX[2],json.dumps(meta,separators=(",",":"),ensure_ascii=False))
            verify(db,stage,results)
    finally:
        db.close()
    if not new:
        for filename in INDEX:
            (stage/filename).unlink()
        stage.rmdir()
        return results,version(parent)
    with snapshot(False,stage) as store:
        for r in results:
            if r.get("block_id"):
                found=store.get_chunk(r["block_id"])
                if not found or not Path(found["path"]).is_file():
                    raise ValueError("unreadable staged evidence")
        from ..retrieval.search import search_kb
        smoke=search_kb(store,"VASP NELM",filters={"doc_type":"tutorial"},top_k=3)
        if not smoke.get("evidences"):
            raise RuntimeError("retrieval smoke failed")
    dump(stage/"release.json",dict(version=name,parent=version(parent),hashes={f:sha(stage/f) for f in INDEX},changes=results))
    if current()!=parent:
        raise RuntimeError("base changed")
    atomic(LIB/"CURRENT",name)
    try:
        with snapshot(False) as store:
            if store.release!=name or any(not store.get_chunk(r["block_id"]) for r in results if r.get("block_id")):
                raise RuntimeError("live verification failed")
    except BaseException:
        atomic(LIB/"CURRENT",version(parent))
        raise
    cleanup({name,version(parent)})
    return results,name


def cleanup(keep):
    for directory in (LIB/"versions").iterdir():
        if directory.name in keep or not re.fullmatch(r"v[0-9a-f]{20}",directory.name) or directory.resolve().parent!=(LIB/"versions").resolve():
            continue
        if not (directory/"release.json").is_file():
            continue
        if {p.name for p in directory.iterdir()}!=set(INDEX)|{"release.json"}:
            continue
        try:
            (WORK/"staging").mkdir(parents=True,exist_ok=True)
            retired=WORK/"staging"/("retired-"+directory.name)
            os.replace(directory,retired)
            for f in (*INDEX,"release.json"):
                (retired/f).unlink()
            retired.rmdir()
        except OSError:
            continue


def rollback():
    active=current()
    if active==BASE:
        return "base"
    parent=json.loads((active/"release.json").read_text("utf8"))["parent"]
    if parent!="base":
        if not re.fullmatch(r"v[0-9a-f]{20}",parent):
            raise ValueError("invalid parent")
        target=LIB/"versions"/parent
        if not target.exists():
            parent="base"
        else:
            hashes=json.loads((target/"release.json").read_text("utf8"))["hashes"]
            if any(sha(target/f)!=hashes[f] for f in INDEX):
                raise ValueError("damaged backup")
    atomic(LIB/"CURRENT",parent)
    return parent
