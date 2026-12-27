from __future__ import annotations
from datetime import date, timedelta
import json
import os
import re
import time
import xml.etree.ElementTree as ET
import requests

from .ingestion import canonical, key
from ..corpus.fetch_openalex import QUERIES

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
QUERY = QUERIES + ["CO electroreduction copper C-C coupling","electrochemical water orientation metal interface hydrogen bonding"]
SESSION = requests.Session()
SESSION.headers.update({"User-Agent":"ElectroCatUpdater/1.2"})
TOPIC = re.compile(r"(?i)co[2₂]rr|electro.*(?:co[2₂]|carbon (?:di|mon)oxide)|(?:co[2₂]|carbon (?:di|mon)oxide).*(?:reduct|electro)|\bco\s+(?:electroreduction|reduction)|electrode.{0,40}(?:water|electrolyte|interface)|electric(?:al)? double layer|electrocatal|solid.liquid interface")
EXCLUDE = re.compile(r"(?i)photocatal|lithium.ion batter|sodium.ion batter|retraction notice|^retracted")
SOURCES = {"crossref","epmc","arxiv","openalex"}


def initialize(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS windows(id text primary key,start text,stop text,cursor text,done integer,error text);
        CREATE TABLE IF NOT EXISTS papers(doi text primary key,meta text,stage text,reason text default '',retry text default '');
        CREATE TABLE IF NOT EXISTS downloads(doi text,path text primary key,si integer,origin text);
        CREATE TABLE IF NOT EXISTS batches(folder text primary key,content text,status text);
        CREATE TABLE IF NOT EXISTS extras(doi text,path text primary key);
    """)


def window(previous,today):
    if previous and not previous["done"]:
        return previous["start"],previous["stop"],previous["cursor"]
    baseline = date.fromisoformat(previous["stop"]) if previous else today
    start = min(today,baseline)-timedelta(days=30)
    return start.isoformat(),today.isoformat(),""


def request(url,params):
    for attempt in range(3):
        r = SESSION.get(url,params=params,timeout=(8,35))
        if r.status_code not in (429,500,502,503,504) or attempt==2:
            r.raise_for_status()
            return r
        retry = r.headers.get("Retry-After","")
        if retry and (not retry.isdigit() or int(retry)>30):
            r.raise_for_status()
        time.sleep(int(retry) if retry else 2**(attempt+1))


def page(source,query,start,stop,cursor):
    if source=="openalex":
        filters = f"from_publication_date:{start},to_publication_date:{stop}"
        args={"filter":filters,"per_page":100}
        if query.startswith("cites:"):
            args["filter"]+=","+query
        else:
            args["search"]=query
        if os.environ.get("OPENALEX_API_KEY"):
            args["api_key"]=os.environ["OPENALEX_API_KEY"]
            args["cursor"]=cursor if cursor and not cursor.isdecimal() else "*"
        else:
            if cursor and not cursor.isdecimal():
                raise ValueError("key_required_for_cursor")
            args["page"]=int(cursor or 1)
            if args["page"]>100:
                raise ValueError("key_required_for_cursor")
        obj=request("https://api.openalex.org/works",args).json()
        items=[]
        for row in obj["results"]:
            if row.get("is_retracted"):
                continue
            abstract=" ".join(word for _,word in sorted((i,w) for w,places in (row.get("abstract_inverted_index") or {}).items() for i in places))
            items.append(dict(doi=row.get("doi"),title=row.get("title"),year=row.get("publication_year"),abstract=abstract,
                    authors=", ".join(a["author"]["display_name"] for a in row.get("authorships",[])[:12] if a.get("author",{}).get("display_name")),
                    journal=((row.get("primary_location") or {}).get("source") or {}).get("display_name") or ""))
        if "page" in args:
            return items,str(args["page"]+1) if args["page"]*100 < obj["meta"]["count"] else None
        return items,obj["meta"].get("next_cursor") if len(obj["results"])>=100 else None
    if source=="crossref":
        args={"query.title":query,"filter":f"from-index-date:{start},until-index-date:{stop}","cursor":cursor or "*","rows":200,
              "select":"DOI,title,issued,container-title,type"}
        if query=="chemrxiv":
            args.pop("query.title")
            args["filter"]+=",prefix:10.26434"
        obj=request("https://api.crossref.org/works",args).json()["message"]
        items=[dict(doi=r["DOI"],title=(r.get("title") or [""])[0],year=r.get("issued",{}).get("date-parts",[[None]])[0][0] if (r.get("issued",{}).get("date-parts") or [[]])[0] else None,
                    journal=(r.get("container-title") or [""])[0]) for r in obj["items"] if r.get("type") in ("posted-content","journal-article")]
        return items,obj.get("next-cursor") if len(obj["items"])==200 else None
    if source=="epmc":
        args={"format":"json","pageSize":200,"cursorMark":cursor or "*",
              "query":f"({query}) AND FIRST_IDATE:[{start} TO {stop}]"}
        obj=request(EPMC+"search",args).json()
        rows=obj["resultList"]["result"]
        return [dict(doi=r.get("doi"),title=r.get("title"),pmcid=r.get("pmcid") if r.get("isOpenAccess")=="Y" else None,
                     year=r.get("pubYear"),journal=r.get("journalTitle",""),authors=r.get("authorString","")) for r in rows],obj.get("nextCursorMark") if len(rows)==200 else None
    time.sleep(3)
    start_at=int(cursor or 0)
    args={"search_query":f'({query}) AND submittedDate:[{start.replace("-","")}0000 TO {stop.replace("-","")}2359]',
          "start":start_at,"max_results":100}
    feed=ET.fromstring(request("https://export.arxiv.org/api/query",args).content)
    items=[]
    for item in feed.findall("{*}entry"):
        aid=item.findtext("{*}id","").split("/")[-1]
        if not re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?",aid):
            raise ValueError("arxiv_invalid_response")
        items.append(dict(doi="arxiv:"+aid.split("v")[0],aid=aid,title=item.findtext("{*}title"),
                          abstract=item.findtext("{*}summary"),year=item.findtext("{*}published","")[:4]))
    return items,str(start_at+len(items)) if len(items)==100 else None


def jobs(catalog):
    for query in QUERY:
        yield "openalex",query
    seeds=[row[0].rsplit("/",1)[-1] for row in catalog.execute(
        "select record_id from catalog where scope_status='direct_scope_candidate' and record_id is not null order by recent_citations_since_2023 desc limit 20")]
    seeds=[s for s in seeds if re.fullmatch(r"W[0-9]+",s)]
    if seeds:
        yield "openalex","cites:"+"|".join(seeds)
    for query in ["CO2 electroreduction","electrode electrolyte interface","chemrxiv"]:
        yield "crossref",query
    yield "epmc",'TITLE_ABS:"CO2 electroreduction" OR TITLE_ABS:"CO2 reduction" OR TITLE_ABS:"electrode electrolyte interface"'
    yield "arxiv",'all:"CO2 reduction" OR all:"electrocatalysis" OR all:"electrode electrolyte"'


def save_paper(db,record):
    doi=canonical(record.get("doi") or "")
    title=" ".join((record.get("title") or "").split())
    if not re.fullmatch(r"(?:10\.\d{4,9}/[-\w.()/+:;]+|arxiv:\d{4}\.\d{4,5})",doi) or not title:
        return
    body=(title+" "+(record.get("abstract") or ""))[:6000]
    core=re.search(r"(?i)co[2₂]rr|co[2₂]\b|carbon (?:di|mon)oxide|\bco\s+(?:electro)?reduction|\bcorr\b|electrode.{0,40}(?:water|electrolyte)|double.layer|constant.potential|solid.liquid|grand.canonical|interfacial water",body)
    if not core or not TOPIC.search(body) or EXCLUDE.search(title):
        return
    prev=db.execute("select meta from papers where doi=?",(doi,)).fetchone()
    old=json.loads(prev[0]) if prev else {}
    meta=old | {k:v for k,v in record.items() if v}
    meta.update(doi=doi,title=title)
    db.execute("insert into papers(doi,meta,stage) values(?,?,'pending') on conflict(doi) do update set meta=excluded.meta",
               (doi,json.dumps(meta,ensure_ascii=False)))


def discover(db,catalog,notify,sources=None,one=False):
    errors=[]
    blocked=set()
    for source,query in jobs(catalog):
        if sources and source not in sources:
            continue
        label=source+":"+key(query)[:16]
        prev=db.execute("select * from windows where id=?",(label,)).fetchone()
        start,stop,cursor=window(prev,date.today())
        while True:
            try:
                if source in blocked:
                    raise ValueError("source_paused")
                notify("discover",source=source,query=query[:75],start=start,stop=stop)
                items,nxt=page(source,query,start,stop,cursor)
                if nxt and nxt==cursor:
                    raise ValueError("cursor_stalled")
                with db:
                    for item in items:
                        save_paper(db,item)
                    db.execute("insert or replace into windows values(?,?,?,?,?,?)",(label,start,stop,nxt or "",int(not nxt),""))
                if not nxt or one:
                    break
                cursor=nxt
                time.sleep(.35)
            except Exception as exc:
                reason=str(exc) if isinstance(exc,ValueError) and str(exc) in ("source_paused","key_required_for_cursor","cursor_stalled") else type(exc).__name__
                if isinstance(exc,requests.HTTPError):
                    reason="HTTP "+str(exc.response.status_code)
                if reason in ("HTTP 429","HTTP 403","HTTP 401","ConnectionError","ProxyError","SSLError"):
                    blocked.add(source)
                errors.append({"source":source,"query":query,"reason":reason})
                with db:
                    db.execute("insert or replace into windows values(?,?,?,?,0,?)",(label,start,stop,cursor,reason))
                break
        if one:
            break
    return errors
