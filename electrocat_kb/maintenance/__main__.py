from __future__ import annotations
import argparse
import csv
from collections import Counter
import datetime
import json
import os
from pathlib import Path
import sqlite3
import sys
import traceback
import uuid

from .runtime import WORK, HOME, ROOT, PERSONAL, current, version, connect_ro
from .release import locked, publish, rollback, dump, verify
from .ingestion import paths, personal_import
from .discover import initialize, discover, SOURCES
from .acquire import acquire, reconcile


def say(result):
    print(json.dumps(result,ensure_ascii=False,default=str),flush=True)


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def report(rows):
    return dict(counts=dict(Counter(row["status"] for row in rows)),items=rows[:15],total=len(rows))


def update(args):
    progress=WORK/"progress.json"
    task=uuid.uuid4().hex[:12]
    def notify(stage,**extra):
        result=dict(job=task,time=stamp(),stage=stage,**extra)
        if not args.dry_run:
            dump(progress,result)
        say(result)
    catalog=connect_ro(current()/"kb.sqlite")
    if args.dry_run:
        state=sqlite3.connect(":memory:")
        if (WORK/"state.sqlite").exists():
            origin=connect_ro(WORK/"state.sqlite")
            origin.backup(state)
            origin.close()
    else:
        state=sqlite3.connect(WORK/"state.sqlite",timeout=25)
    state.row_factory=sqlite3.Row
    initialize(state)
    try:
        if args.manual_only:
            errors=[]
        else:
            errors=discover(state,catalog,notify,args.sources,args.probe)
        count=state.execute("select count(*) from papers where stage='pending'").fetchone()[0]
        if args.dry_run:
            notify("preview",pending=count,errors=errors,examples=[r[0] for r in state.execute("select doi from papers where stage='pending' limit 10")])
            return
        run=WORK/"runs"/task
        run.mkdir(parents=True)
        entries=list(paths(args.files or []))
        inbox=WORK/"inbox_manual"
        if inbox.is_dir():
            entries.extend(paths([inbox]))
        entitled=False
        if not args.manual_only:
            downloaded,entitled=acquire(state,catalog,run,notify,args.public_only)
            entries.extend(downloaded)
        catalog.close()
        notify("building",files=len(entries),errors=errors)
        rows,active=publish(entries)
        catalog=connect_ro(current()/"kb.sqlite")
        if not args.manual_only:
            reconcile(state,catalog,rows)
        pending=[dict(row) for row in state.execute("select doi,stage,reason,retry from papers where stage!='complete'")]
        extras=state.execute("select count(*) from extras").fetchone()[0]
        details=WORK/"reports"/task
        details.mkdir(parents=True)
        dump(details/"result.json",dict(version=active,changes=rows,errors=errors,pending=pending))
        for filename,records,cols in (("changed",rows,["doi","doc_id","status","file","reason","chunks"]),("pending",pending,["doi","stage","reason","retry"]),("sources",errors,["source","query","reason"])):
            with (details/(filename+".csv")).open("w",encoding="utf-8-sig",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=cols)
                writer.writeheader()
                for r in records:
                    writer.writerow({k:("'"+str(r[k]) if str(r[k]).startswith(("=","+","-","@")) else r[k]) for k in cols if k in r})
        partial=errors or pending or any(r["status"]=="review" for r in rows)
        notify("partial" if partial else "complete",version=active,pending=len(pending),source_errors=len(errors),entitled=entitled,
               report=str(details),other_attachments=extras,**report(rows))
    except BaseException as exc:
        notify("interrupted",error=type(exc).__name__)
        raise
    finally:
        catalog.close()
        state.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["personal","update","status","rollback","check","selftest"])
    parser.add_argument("files",nargs="*")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--public-only",action="store_true")
    parser.add_argument("--manual-only",action="store_true")
    parser.add_argument("--probe",action="store_true")
    parser.add_argument("--sources",nargs="+",choices=sorted(SOURCES))
    args=parser.parse_args()
    if args.probe and not args.dry_run:
        parser.error("--probe requires --dry-run")
    if args.action=="selftest":
        from .ingestion import encode
        from .acquire import cli
        import tempfile
        with tempfile.TemporaryDirectory(dir=HOME) as tmp:
            probe=Path(tmp)/"check.sqlite"
            with sqlite3.connect(probe) as conn:
                conn.execute("create virtual table test using fts5(text)")
            conn.close()
        vectors=encode(["CO2 reduction on Cu(100) with explicit water"])
        say(dict(embedding_dim=int(vectors.shape[1]),fts5=True,storage_writable=True,
                 paper_search_available=bool(cli()),network_used=False))
        return
    if args.action=="status":
        progress=WORK/"progress.json"
        say(dict(version=version(current()),personal=PERSONAL.exists(),last=json.loads(progress.read_text("utf8")) if progress.exists() else None))
        return
    if args.action=="check":
        active=current()
        db=connect_ro(active/"kb.sqlite")
        try:
            say({"version":version(active),"coverage":verify(db,active)})
        finally:
            db.close()
        return
    with locked("personal" if args.action=="personal" else "updater"):
        if args.action=="personal":
            if not args.files:
                parser.error("personal requires file or folder")
            rows=personal_import(args.files)
            logfile=WORK/"reports"/("personal-"+uuid.uuid4().hex[:12]+".json")
            dump(logfile,rows)
            say(dict(report=str(logfile),**report(rows)))
        elif args.action=="rollback":
            say({"restored":rollback()})
        else:
            update(args)


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        say({"error":type(exc).__name__,"detail":str(exc)[:200] if isinstance(exc,(ValueError,RuntimeError,sqlite3.Error)) else "check local permissions and dependencies"})
        sys.exit(1)
