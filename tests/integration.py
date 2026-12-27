import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import date
import sqlite3

import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_instance = tempfile.TemporaryDirectory(prefix="electrocat-test-")
os.environ["ELECTROCAT_INSTANCE"] = _instance.name
os.environ["HF_HUB_OFFLINE"] = "1"
from electrocat_kb.maintenance.runtime import HOME, ROOT
from electrocat_kb.maintenance.discover import window,initialize,save_paper
from electrocat_kb.maintenance.ingestion import personal_import


def check(test, message):
    if not test:
        raise RuntimeError(message)


def offline():
    check(os.environ.get("ELECTROCAT_INSTANCE") and HOME!=ROOT,"isolated directory required")
    db=sqlite3.connect(":memory:")
    initialize(db)
    check(window(None,date(2026,12,27))==("2026-11-27","2026-12-27",""),"wrong first window")
    check(window(dict(start="a",stop="b",cursor="c",done=0),date.today())==("a","b","c"),"wrong resume")
    for _ in range(2):
        save_paper(db,{"doi":"10.99999/electrocat-test","title":"CO2 electroreduction over copper"})
    check(db.execute("select count(*) from papers").fetchone()[0]==1,"dedup")
    db.close()
    skill=(ROOT/"skill/SKILL.md").read_text("utf8")
    check(all(w in skill for w in ("存进电子猫","更新电子猫","只读","electrocat_kb.maintenance")),"routing")
    group=HOME/"中文 文章"
    group.mkdir()
    title="Model study for CO2 electroreduction on copper in explicit water"
    doi="10.99999/electrocat-test"
    text=title+"\nDOI "+doi+"\nComputational Methods\nA density functional theory calculation used VASP with a plane wave cutoff energy of 450 eV. A Cu(100) slab interacted with 32 water molecules."
    (group/"paper.txt").write_text(text,encoding="utf8")
    (group/"paper_si.md").write_text("Supporting Information\n"+text+"\nAdditional tests of explicit solvation.",encoding="utf8")
    process=subprocess.Popen([sys.executable,"-X","utf8","-m","electrocat_kb.mcp_server.server"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,encoding="utf8")
    counter=0
    def send(method,params,notice=False):
        nonlocal counter
        counter+=1
        msg={"jsonrpc":"2.0","method":method,"params":params}
        if not notice:
            msg["id"]=counter
        process.stdin.write(json.dumps(msg)+"\n")
        process.stdin.flush()
        if not notice:
            result=json.loads(process.stdout.readline())
            check("result" in result,result.get("error"))
            return result["result"]
    def tool(name,**args):
        result=send("tools/call",dict(name=name,arguments=args))
        check(not result.get("isError"),"tool error "+name)
        return json.loads(result["content"][0]["text"])
    try:
        init=send("initialize",dict(protocolVersion="2024-11-05",capabilities={},clientInfo={"name":"verify","version":"1"}))
        check(init["serverInfo"]["version"]=="1.2.0-readonly","wrong server")
        send("notifications/initialized",{},True)
        tools=send("tools/list",{})["tools"]
        check(len(tools)==6 and all(t["name"]!="ingest" for t in tools),"readonly")
        old=tool("search_kb",query="VASP NELM",filters={"doc_type":"tutorial"})
        check(old["evidences"],"guide retrieval")
        rows=personal_import([group])
        check({r["status"] for r in rows}=={"added","si_added"},str(rows))
        check(all(r["status"]=="duplicate" for r in personal_import([group])),"idempotence")
        (group/"paper.txt").unlink()
        (group/"paper_si.md").unlink()
        evidence=tool("search_kb",query=doi)["evidences"]
        check(evidence and evidence[0]["source_store"]=="personal","personal evidence")
        check(not tool("search_kb",query=doi,include_personal=False)["evidences"],"isolation")
        detail=tool("read_paper",doc_id=doi,is_si=True)
        check(detail["count"]==1,"si pairing")
        check(tool("query_params",query="cutoff 450 eV",filters={"doi":doi})["rows"],"parameter extraction")
        for row in rows:
            found=tool("get_source",block_id=row["block_id"])
            check(Path(found["path"]).is_file() and found["source_store"]=="personal","archived evidence")
    finally:
        process.stdin.close()
        process.wait(timeout=20)
    print(json.dumps(dict(mcp="stdio",tools=len(tools),tutorial=True,personal=True,si=True,dedup=True,
        archived=True,incremental_window=True,network_download_tested=False,agent_session_tested=False)))


if __name__=="__main__":
    offline()
