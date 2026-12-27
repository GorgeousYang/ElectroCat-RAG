from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import uuid
import unicodedata

import numpy as np

from .runtime import ROOT, HOME, PERSONAL, connect_ro, current
from ..ingest.parser import parse_pdf
from ..ingest.chunker import chunk_pages
from ..ingest.secrets_scan import scan_text
from ..ingest.params_extractor import extract_params_for_doc
from ..retrieval.tokenizer import tokenize
from ..retrieval.vector_index import VectorIndex
from ..retrieval.search import load_config

SUPPORTED = {".pdf",".docx",".md",".txt"}
DOI = re.compile(r"10\.\d{4,9}/[-a-z0-9._;()/+:]+",re.I)
SUP = re.compile(r"(?i)\b(?:supporting|supplementary|supplemental)\s+(?:information|material|data|methods|file)|补充材料")
NONSI = re.compile(r"peer.review|reviewer.comments|author.response|accepted.manuscript|transparent.peer|reporting.summary|_auv\.pdf|description of additional supplementary",re.I)
COMPUTE = re.compile(r"(?i)\b(?:DFT|AIMD|VASP|CP2K|GPAW|JDFTx|Quantum ESPRESSO|VASPsol)\b|density.functional|constant.potential|grand.canonical|first.principles|ab.initio|molecular.dynamics|machine.learning potential")
MODEL = VectorIndex(ROOT,load_config(ROOT))


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for part in iter(lambda: stream.read(1024*1024), b""):
            digest.update(part)
    return digest.hexdigest()


def key(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def norm(text):
    return re.sub(r"[\W_]+","",unicodedata.normalize("NFKC",text or "").lower())


def canonical(value):
    return re.sub(r"\.s\d{3}$","",re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)","",value.strip().lower()).rstrip(".,;"))


def encode(texts):
    if not MODEL._ensure_embedder():
        raise RuntimeError("offline encoder unavailable")
    matrix = np.stack(list(MODEL._embedder.embed(texts,batch_size=32))).astype("float32")
    lengths = np.linalg.norm(matrix,axis=1,keepdims=True)
    if matrix.shape != (len(texts),384) or not np.isfinite(matrix).all() or (lengths==0).any():
        raise ValueError("bad embedding")
    return (matrix/lengths).astype("<f2")


def encoded_input(title, section, text):
    return f"{title} | {section or ''}\n{text[:1800]}"


def paths(items):
    for item in items:
        p = Path(item).expanduser().absolute()
        if not p.exists():
            yield {"file":str(p),"error":"not_found"}
            continue
        if getattr(p.lstat(),"st_file_attributes",0) & 1024 or p.is_symlink():
            yield {"file":str(p),"error":"link_skipped"}
            continue
        if p.is_file():
            yield {"file":str(p)}
            continue
        for folder, dirs, files in os.walk(p):
            dirs[:] = [d for d in dirs if not d.startswith(".") and not (getattr((Path(folder)/d).lstat(),"st_file_attributes",0)&1024)]
            for name in files:
                path = Path(folder)/name
                if path.suffix.lower() in SUPPORTED and not name.startswith(("~",".")) and not (getattr(path.lstat(),"st_file_attributes",0)&1024):
                    yield {"file":str(path)}


def read(entry):
    file = Path(entry["file"])
    if file.suffix.lower() not in SUPPORTED or file.stat().st_size > 256*1024**2:
        raise ValueError("unsupported_file")
    digest = sha(file)
    pages = parse_pdf(file)
    for pg in pages:
        pg["text"] = pg["text"].replace("\x00","")
        for block in pg.get("blocks",[]):
            block["text"] = block["text"].replace("\x00","")
    text = "\n".join(p["text"] for p in pages).strip()
    if file.suffix.lower() in (".md",".txt"):
        pages=[{"page":i+1,"text":text[start:start+3500],"blocks":[],"text_source":"text"}
               for i,start in enumerate(range(0,len(text),3500))]
    if scan_text(text) or scan_text(file.name):
        raise ValueError("sensitive_content")
    if len(text)<70 or text.count("\ufffd")>len(text)*.01 or len(norm(text))<40:
        raise ValueError("needs_ocr_or_unreadable")
    head = pages[0]["text"][:3500].strip()
    if NONSI.search(file.name+" "+head[:140]):
        raise ValueError("not_research_evidence")
    si = bool(entry.get("si") or SUP.search(head[:250]) or re.search(r"(?i)(?:^|[_ .-])(?:si|supp|supplement|esi|moesm)\d*(?:$|[_ .-])",file.stem))
    first=pages[0]["text"].replace("\u200b","")
    tagged=re.findall(r"(?i)(?:\bdoi\s*:\s*|doi\.org/)(10\.\d{4,9}/[-a-z0-9._;()/+:]+)",first)
    found = list(dict.fromkeys(canonical(x) for x in (tagged or DOI.findall(head))))
    expected = canonical(entry.get("doi",""))
    title = entry.get("title") or next((l.strip("# \t") for l in head.splitlines() if len(l.strip())>12),file.stem)[:400]
    if not entry.get("title") and not si:
        first_title=next((b["text"] for b in pages[0].get("blocks",[]) if len(b["text"])>=25 and not DOI.search(b["text"])),"")
        if 25<=len(first_title)<=380 and norm(title) in norm(first_title):
            title=" ".join(first_title.split())
    title_ok = len(norm(title))>=15 and norm(title) in norm(head)
    if not expected and len(found)>1:
        raise ValueError("multiple_doi_review")
    if expected and found and expected not in found and not expected.startswith("arxiv:"):
        raise ValueError("doi_conflict")
    if expected and entry.get("network") and expected not in found and not title_ok and not (si and entry.get("verified_label")):
        raise ValueError("identity_unconfirmed")
    if entry.get("network") and not si and not title_ok and not expected.startswith("arxiv:"):
        from difflib import SequenceMatcher
        if SequenceMatcher(None,norm(title),norm(head)[:len(norm(title))]).ratio()<.75:
            raise ValueError("title_review")
    if entry.get("network") and not si and (len(text)<2300 or len(pages)<2 and file.suffix.lower()==".pdf"):
        raise ValueError("fulltext_unconfirmed")
    if entry.get("network") and si and not SUP.search(head[:600]) and not entry.get("verified_label") and expected not in found:
        raise ValueError("si_role_unconfirmed")
    doi = expected or next(iter(found),"")
    if not doi:
        arxiv = re.search(r"arxiv:\s*(\d{4}\.\d{4,5})",head,re.I)
        if arxiv:
            doi = "arxiv:"+arxiv[1]
    parsed = dict(entry)
    parsed.update(doi=doi,si=si,title=title,digest=digest,detected=next(iter(found),""),
                  text_hash=key(norm(text)),pages=pages,head=head)
    return parsed


def personal_db(base):
    PERSONAL.parent.mkdir(exist_ok=True,parents=True)
    db = sqlite3.connect(PERSONAL,timeout=30)
    db.row_factory = sqlite3.Row
    if not db.execute("select 1 from sqlite_master where name='settings'").fetchone():
        with db:
            db.execute("BEGIN IMMEDIATE")
            for name in ("docs","chunks","params","catalog","chunks_fts"):
                db.execute(base.execute("select sql from sqlite_master where name=?",(name,)).fetchone()[0])
            db.execute("create table settings(key text primary key,value text)")
            db.execute("insert into settings values('revision','empty')")
            db.execute("create index by_doc on chunks(doc_id)")
            db.execute("create table embeddings(id text primary key,vec blob not null)")
    return db


def insert(db,table,record):
    cols = ",".join(record)
    marks = ",".join("?" for _ in record)
    db.execute(f"INSERT INTO {table}({cols}) VALUES({marks})",tuple(record.values()))


def lookup(db,doi):
    if doi:
        return db.execute("SELECT * FROM docs WHERE is_canonical=1 and lower(doi)=?",(doi,)).fetchone()


def chunks_for(record,doc_id,rel):
    si = record["si"]
    records = chunk_pages(record["pages"],Path(record["file"]),is_si=si,source_path=rel)
    ref = False
    out = []
    section = "Supporting Information" if si else ""
    for chunk in records:
        text = chunk["text"].strip()
        if re.match(r"(?i)^(?:references|bibliography|参考文献)\s*(?:\n|$|\[?\d)",text):
            ref = True
        if re.match(r"(?i)^(?:computational (?:details|methods)|methods|simulation model|calculation details)",text):
            section = "Computational Methods"
        if not text or len(re.findall(r"(?m)^\s*[A-Z][a-z]?\s+[-.\d]+\s+[-.\d]+\s+[-.\d]+",text))>12:
            continue
        for start in range(0,len(text),1450):
            part = text[start:start+1450]
            seq = len(out)
            out.append(dict(id=key(f"{doc_id}:{record['digest']}:{seq}")[:24],doc_id=doc_id,parent_id=record["digest"],
                text=part,page=chunk["page"],section=section,is_si=int(si),bbox=json.dumps(chunk.get("bbox")),
                text_source=chunk.get("text_source","text"),chunk_index=seq,is_reference=int(ref),source_path=rel,embedding_backend="bge"))
    if not any(not c["is_reference"] for c in out):
        raise ValueError("no_usable_text")
    return out


def write_record(db,base,r,personal):
    doi,si,digest = r["doi"],r["si"],r["digest"]
    existing = lookup(db,doi) or lookup(base,doi)
    if si and not doi:
        opening=norm(r["head"])
        matched={}
        for source in (base,db):
            for candidate in source.execute("select * from docs where is_canonical and doc_type='paper'"):
                title_key=norm(candidate["title"])
                if len(title_key)>=28 and title_key in opening:
                    matched[candidate["id"]]=candidate
        if len(matched)==1:
            existing=next(iter(matched.values()))
            doi=existing["doi"] or ""
    if si and existing and not r.get("network") and doi and r["detected"] and canonical(existing["doi"] or "")!=r["detected"]:
        raise ValueError("si_doi_mismatch")
    if si and not existing:
        raise ValueError("unmatched_si")
    if existing and not si:
        if existing["content_sha256"]==digest:
            return {"status":"duplicate","doc_id":existing["id"]}
        for source in (db,base):
            if source.execute("select 1 from sqlite_master where name='assets'").fetchone() and source.execute(
                "select 1 from assets where doc_id=? and textual=?",(existing["id"],r["text_hash"])).fetchone():
                return {"status":"duplicate","doc_id":existing["id"]}
        raise ValueError("existing_doi_other_file_review")
    ident = existing["id"] if existing else key(doi or digest)[:20]
    for source in (db,base):
        previous = source.execute("select id from docs where content_sha256=?",(digest,)).fetchone()
        if previous:
            return {"status":"duplicate","doc_id":previous[0]}
        if not doi and not si and source.execute("select 1 from sqlite_master where name='assets'").fetchone():
            same=source.execute("select doc_id from assets where textual=?",(r["text_hash"],)).fetchone()
            if same:
                return {"status":"duplicate","doc_id":same[0]}
        if source.execute("select 1 from sqlite_master where name='assets'").fetchone() and source.execute(
            "select 1 from assets where doc_id=? and (digest=? or textual=?)",(ident,digest,r["text_hash"])).fetchone():
            return {"status":"duplicate","doc_id":ident}
    if existing:
        for raw in json.loads(existing["si_files_json"] or "[]"):
            path = (ROOT if raw.startswith("data/") else HOME)/raw
            if path.is_file() and sha(path)==digest:
                return {"status":"duplicate","doc_id":ident}
    file = Path(r["file"])
    rel = ("personal" if personal else "library")+"/objects/"+digest+file.suffix.lower()
    dest = HOME/rel
    dest.parent.mkdir(parents=True,exist_ok=True)
    chunks = chunks_for(r,ident,rel)
    useful = [c for c in chunks if not c["is_reference"]]
    body = "\n".join(c["text"] for c in useful)
    has_dft = int(bool(COMPUTE.search(body)))
    if r.get("network") and not si and not has_dft and not re.search(r"(?i)review|perspective|simulation|microkinetic|theoretical",r["title"]):
        raise ValueError("needs_method_review")
    pre = int(doi.startswith(("10.26434/","10.48550/","arxiv:","10.21203/")) or bool(re.search("(?i)preprint|arxiv:|chemrxiv",r["head"][:450])))
    ver = "preprint" if pre else "unverified"
    title = existing["title"] if existing else r["title"]
    year = existing["year"] if existing else r.get("year")
    meta = dict(id=ident,title=title,doi=doi,doc_type="paper",path=rel,year=year,content_sha256=digest,has_dft=has_dft,
        authors=r.get("authors",""),journal=r.get("journal",""),retrieved_at=datetime.now(timezone.utc).isoformat(),
        local_file_version=ver,is_preprint=pre,file_doi_detected=r["detected"],version=ver,parse_quality="text",
        source_channel=r.get("origin","personal" if personal else "manual"),identity_check="automatic")
    vec = encode([encoded_input(title,c["section"],c["text"]) for c in useful])
    params = extract_params_for_doc(ident,useful)
    if dest.is_symlink() or not dest.resolve().is_relative_to(HOME):
        raise ValueError("unsafe_archive_location")
    if not dest.exists():
        tmp = dest.with_suffix("."+uuid.uuid4().hex+".part")
        try:
            shutil.copyfile(file,tmp)
            if sha(tmp)!=digest:
                raise ValueError("file_changed")
            os.replace(tmp,dest)
        finally:
            tmp.unlink(missing_ok=True)
    if sha(dest)!=digest:
        raise ValueError("archive_hash_mismatch")
    db.execute("SAVEPOINT article")
    try:
        if not existing:
            insert(db,"docs",meta)
            if not lookup_catalog(db,doi):
                insert(db,"catalog",dict(id=ident,record_id=ident,title=title,doi=doi,year=year,authors=meta["authors"],
                    journal=meta["journal"],abstract=r.get("abstract",""),relevance=8,matched_queries="[]",source=meta["source_channel"],
                    scope_status="direct_scope_candidate",current_use_status="active_use_candidate"))
        else:
            if not db.execute("select 1 from docs where id=?",(ident,)).fetchone():
                insert(db,"docs",dict(existing))
            files = json.loads(existing["si_files_json"] or "[]")
            info = json.loads(existing["si_meta_json"] or "{}")
            files.append(rel)
            info[rel] = dict(evidence_version="attached_si",associated_doi=doi,version_match="mismatch_risk" if existing["is_preprint"] else "unverified")
            db.execute("update docs set has_si=1,si_files_json=?,si_meta_json=?,has_dft=max(has_dft,?) where id=?",
                       (json.dumps(files),json.dumps(info),has_dft,ident))
        for chunk in chunks:
            insert(db,"chunks",chunk)
            context = f"[Title: {title} | Year: {year or ''} | Type: paper{' SI' if si else ''} | Section: {chunk['section']}] {chunk['text']}"
            db.execute("insert into chunks_fts values(?,?,?,?,?,?)",(" ".join(tokenize(context)),chunk["id"],ident,"paper",int(si),chunk["is_reference"]))
        for param in params:
            insert(db,"params",{name:param.get(name) for name in ("doc_id","field","value","unit","ref_electrode","source_page","source_block_id","is_si","quote")})
        db.execute("insert into assets values(?,?,?,?,?)",(ident,digest,r["text_hash"],rel,file.name))
        if personal:
            db.executemany("insert into embeddings values(?,?)",[(c["id"],v.tobytes()) for c,v in zip(useful,vec)])
            db.execute("update settings set value=? where key='revision'",(uuid.uuid4().hex,))
        db.execute("RELEASE article")
    except BaseException:
        db.execute("ROLLBACK TO article")
        db.execute("RELEASE article")
        raise
    return dict(status="si_added" if si else "added",doc_id=ident,doi=doi,block_id=useful[0]["id"],chunks=len(chunks),
                path=rel,params=len(params),vectors=None if personal else (useful,vec))


def lookup_catalog(db,doi):
    return doi and db.execute("select 1 from catalog where lower(doi)=?",(doi,)).fetchone()


def ingest(db,base,entries,personal=False):
    db.execute("create table if not exists assets(doc_id text,digest text,textual text,path text,filename text,primary key(doc_id,digest))")
    db.commit()
    results, vectors, pending = [], [], []
    for entry in entries:
        try:
            if entry.get("error"):
                raise ValueError(entry["error"])
            data = read(entry)
            if data["si"]:
                pending.append(entry)
                continue
            write_one(db,base,data,personal,results,vectors)
        except Exception as exc:
            results.append(dict(file=Path(entry["file"]).name,status="review",reason=str(exc)[:180]))
    for entry in pending:
        try:
            data = read(entry)
            write_one(db,base,data,personal,results,vectors)
        except Exception as exc:
            results.append(dict(file=Path(entry["file"]).name,status="review",reason=str(exc)[:180]))
    return results,vectors


def write_one(db,base,data,personal,results,vectors):
    result = write_record(db,base,data,personal)
    addition = result.pop("vectors",None)
    if addition:
        vectors.append(addition)
    result["file"] = Path(data["file"]).name
    results.append(result)


def personal_import(files):
    base = connect_ro(current()/"kb.sqlite")
    db = personal_db(base)
    try:
        rows,_ = ingest(db,base,paths(files),True)
    finally:
        db.close()
        base.close()
    from .runtime import snapshot
    with snapshot() as store:
        for row in rows:
            if row.get("block_id"):
                found = store.get_chunk(row["block_id"])
                if not found or not Path(found["path"]).is_file():
                    raise RuntimeError("personal verification failed")
    return rows
