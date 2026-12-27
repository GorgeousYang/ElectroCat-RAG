from __future__ import annotations
import csv
from datetime import date,timedelta
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import uuid
import zipfile
import xml.etree.ElementTree as ET

from ..corpus.europepmc_fulltext import parse_xml
from .discover import EPMC, SESSION
from .ingestion import SUPPORTED, canonical, key, lookup, NONSI
from .runtime import HOME, WORK
from .release import atomic,dump


def cli():
    return shutil.which("paper-search.cmd") or shutil.which("paper-search")


def school():
    if not cli():
        return False
    result=subprocess.run([cli(),"school","status","--format","text"],capture_output=True,timeout=90)
    text=result.stdout.decode("utf8","replace")
    return result.returncode==0 and bool(re.search(r"(?i)PaperSearch[^\n]*(?:已启用|\benabled\b)",text))


def register(db,doi,file,si,origin):
    file=Path(file).resolve()
    if not file.is_file() or not file.is_relative_to((WORK/"runs").resolve()):
        return
    if file.suffix.lower() in SUPPORTED and not NONSI.search(file.name):
        db.execute("insert or ignore into downloads values(?,?,?,?)",(doi,str(file),int(si),origin))
    else:
        db.execute("insert or ignore into extras values(?,?)",(doi,str(file)))


def fetch(url,limit):
    started=time.monotonic()
    with SESSION.get(url,timeout=(8,60),stream=True) as response:
        response.raise_for_status()
        data=bytearray()
        for chunk in response.iter_content(65536):
            data.extend(chunk)
            if time.monotonic()-started>300:
                raise TimeoutError("download_time_limit")
            if len(data)>limit:
                raise ValueError("file_too_large")
    return bytes(data)


def open_routes(db,record,folder,need_pdf,need_si):
    doi=record["doi"]
    pmc=record.get("pmcid","")
    code=key(doi)[:24]
    if need_pdf and re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?",record.get("aid","")):
        body=fetch("https://arxiv.org/pdf/"+record["aid"],120_000_000)
        if body.startswith(b"%PDF"):
            file=folder/(code+".pdf")
            file.write_bytes(body)
            register(db,doi,file,False,"arxiv")
        time.sleep(3)
    if not re.fullmatch(r"PMC\d+",pmc):
        return
    xml=fetch(EPMC+pmc+"/fullTextXML",30_000_000)
    article=parse_xml(xml)
    if canonical(article["metadata"].get("doi",""))!=doi:
        raise ValueError("xml_doi_mismatch")
    (folder/(code+".xml")).write_bytes(xml)
    if need_pdf:
        text="\n\n".join(b["section"]+"\n"+b["text"] for b in article["blocks"] if b["section"]!="Abstract")
        if len(text)>2300:
            file=folder/(code+".md")
            atomic(file,article["metadata"].get("title","")+"\n"+doi+"\n\n"+text)
            register(db,doi,file,False,"epmc_xml_text")
    if need_si:
        labels={}
        for parent in ET.fromstring(xml).findall(".//supplementary-material"):
            for media in parent.findall(".//media"):
                href=media.get("{http://www.w3.org/1999/xlink}href","")
                labels[Path(href).name]=" ".join("".join(parent.itertext()).split())[:200]
        archive=fetch(EPMC+pmc+"/supplementaryFiles?includeInlineImage=false",150_000_000)
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            if len(z.infolist())>300 or sum(i.file_size for i in z.infolist())>300_000_000:
                raise ValueError("oversized_archive")
            for i,member in enumerate(z.infolist()):
                name=Path(member.filename).name
                ext=Path(name).suffix.lower()
                label=labels.get(name,"")
                if ext not in SUPPORTED|{".csv",".xlsx",".xyz",".cif",".zip",".mp4"} or NONSI.search(name+" "+label):
                    continue
                file=folder/(code+f"-{i}-"+re.sub(r"[^a-zA-Z0-9._-]","_",name[-75:]))
                file.write_bytes(z.read(member))
                verified=bool(re.search("(?i)supplementary information|supporting information",label))
                register(db,doi,file,True,"epmc_labeled_si" if verified else "epmc_supplement")


def collect(db,folder):
    directory=folder/"_run"
    if not directory.is_dir():
        return
    allowed={canonical(item["doi"]) for item in json.loads((folder.parent/(folder.name+".json")).read_text("utf8"))["items"]}
    def add(doi,path,si,channel):
        if doi not in allowed or not path or not isinstance(path,str):
            return
        file=(folder/path).resolve()
        if file.is_relative_to(folder.resolve()):
            register(db,doi,file,si,channel)
    for path in sorted(directory.glob("*/items.jsonl")):
        with path.open(encoding="utf-8-sig",errors="replace") as stream:
            for line in stream:
                try:
                    item=json.loads(line)
                except json.JSONDecodeError:
                    continue
                doi=canonical(item.get("doi") or "")
                if doi not in allowed:
                    continue
                add(doi,item.get("path"),False,"paper-search")
                for part in item.get("supplements") or []:
                    if part.get("status")=="saved" and not NONSI.search(part.get("label") or ""):
                        add(doi,part.get("file"),True,"paper-search-si")
                stages=item.get("stages") or [{}]
                reason=stages[-1].get("code") or item.get("error") or ""
                if reason:
                    db.execute("update papers set reason=? where doi=?",(str(reason)[:110],doi))
    index=directory/"article_index.csv"
    if index.is_file():
        with index.open(encoding="utf-8-sig",errors="replace",newline="") as stream:
            for row in csv.DictReader(stream):
                doi=canonical(row.get("doi") or "")
                add(doi,row.get("pdf"),False,"paper-search")
                if doi in allowed and row.get("reason"):
                    db.execute("update papers set reason=? where doi=? and reason=''",(row["reason"][:100],doi))
    db.commit()


def batch(db,run,content,records,entitled,notify):
    name="ElectroCat_"+content.replace(",","_")+"_"+date.today().isoformat()+"_"+uuid.uuid4().hex[:6]
    folder=run/name
    args=run/(name+".json")
    dump(args,dict(items=[{"doi":r["doi"],"title":r["title"]} for r in records],
         content=content,mode="two_phase",useSciHub=False,useEntitledAccess=entitled,
         folderName=name,savePath=run.as_posix()))
    db.execute("insert into batches values(?,?,'running')",(str(folder),content))
    db.commit()
    notify("downloading",content=content,count=len(records),entitled=entitled,batch=name)
    log=run/(name+".log")
    with log.open("wb") as stream:
        proc=subprocess.Popen([cli(),"run","download_batch","--json-args","@"+args.as_posix()],stdout=stream,stderr=subprocess.STDOUT)
        notify("downloading",batch=name,pid=proc.pid,count=len(records),entitled=entitled)
        try:
            while proc.poll() is None:
                time.sleep(5)
                with log.open("rb") as reader:
                    reader.seek(max(0,log.stat().st_size-3500))
                    tail=reader.read().decode("utf8","replace")
                if re.search(r"人工验证|登录并继续|请.*登录|manual.takeover|login_paused",tail,re.I):
                    notify("needs_login",pid=proc.pid,batch=name,action="请在下载浏览器中完成验证，勿重开批次")
        finally:
            collect(db,folder)
    db.execute("update batches set status=? where folder=?",("done" if proc.returncode==0 else "incomplete",str(folder)))
    db.commit()
    with (run/(name+"-failures.txt")).open("wb") as log:
        subprocess.run([cli(),"failures","--format","text"],stdout=log,stderr=subprocess.STDOUT,timeout=90)


def acquire(db,catalog,run,notify,public_only=False):
    entitled=False
    if not public_only:
        try:
            entitled=school()
        except (OSError,subprocess.SubprocessError):
            pass
    for item in db.execute("select folder from batches where status='running'").fetchall():
        collect(db,Path(item[0]))
        db.execute("update batches set status='reconciled' where folder=?",(item[0],))
        db.commit()
    groups={}
    today=date.today().isoformat()
    rows=db.execute("select doi,meta from papers where stage='pending' and retry<=?",(today,)).fetchall()
    for seq,(doi,raw) in enumerate(rows,1):
        record=json.loads(raw)
        old=lookup(catalog,doi)
        have={row[0] for row in db.execute("select si,path from downloads where doi=?",(doi,)) if Path(row[1]).is_file()}
        want_pdf=not old and 0 not in have
        want_si=not doi.startswith(("arxiv:","10.26434/","10.48550/")) and not (old and old["has_si"]) and 1 not in have
        if (want_pdf or want_si) and (record.get("pmcid") or record.get("aid")):
            notify("open_access",index=seq,total=len(rows))
            try:
                open_routes(db,record,run,want_pdf,want_si)
            except Exception as exc:
                db.execute("update papers set reason=? where doi=?",("open_"+type(exc).__name__,doi))
            db.commit()
            have.update(r[0] for r in db.execute("select si from downloads where doi=?",(doi,)))
        need=[]
        if want_pdf and 0 not in have:
            need.append("pdf")
        if want_si and 1 not in have and entitled:
            need.append("supplements")
        if need and cli() and not doi.startswith("arxiv:"):
            groups.setdefault(",".join(need),[]).append(record)
    for content,items in groups.items():
        batch(db,run,content,items,entitled,notify)
    entries=[]
    for doi,raw in rows:
        for path,si,origin in db.execute("select path,si,origin from downloads where doi=?",(doi,)):
            if Path(path).is_file():
                entries.append(dict(json.loads(raw),file=path,si=bool(si),network=True,origin=origin,verified_label=origin=="epmc_labeled_si"))
    return entries,entitled


def reconcile(db,catalog,items):
    review={r["file"]:r["reason"] for r in items if r["status"]=="review"}
    for row in db.execute("select doi,reason from papers where stage='pending'").fetchall():
        doi,reason=row
        doc=lookup(catalog,doi)
        paths=[Path(p[0]).name for p in db.execute("select path from downloads where doi=?",(doi,))]
        bad=next((review[name] for name in paths if name in review),None)
        if doc and (doc["has_si"] or doi.startswith(("arxiv:","10.26434/","10.48550/"))):
            state,reason="complete",""
        elif bad:
            state,reason="review",bad
        else:
            state="pending"
            reason=reason or ("si_unconfirmed" if doc else "awaiting_fulltext")
        wait=30 if reason in ("no_supplements","supplements_not_supported","si_unconfirmed") else 1
        retry=(date.today()+timedelta(days=wait)).isoformat()
        db.execute("update papers set stage=?,reason=?,retry=? where doi=?",(state,reason,retry,doi))
    db.commit()
