"""Serve the local, read-only ElectroCat main library.

Only loopback connections are accepted. Exposes no ingest, download,
compute, or arbitrary-path endpoint. HTML is self-contained.
"""
from __future__ import annotations

import json
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from electrocat_kb.retrieval import search_kb  # noqa: E402
from electrocat_kb.retrieval.search import load_config  # noqa: E402
from electrocat_kb.retrieval.vector_index import VectorIndex  # noqa: E402
from electrocat_kb.store import Store  # noqa: E402

PKG = ROOT / "electrocat_kb"
from electrocat_kb.maintenance.runtime import snapshot, annotate
SEARCH_LOCK = threading.Lock()

PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>电催化知识库 · 只读检索</title>
<style>
:root{color-scheme:light;--ink:#172820;--muted:#52645b;--bg:#f0f3ec;--card:#fffef9;--line:#d7ded2;--accent:#175e46;--soft:#e1ecdf;--warn:#8a4b08;--warn-bg:#fef3dc}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.7 "Microsoft YaHei",system-ui,sans-serif}
main{max-width:920px;margin:0 auto;padding:52px 22px 86px}header{margin-bottom:26px}.eyebrow{font-size:12px;letter-spacing:.14em;color:var(--accent);font-weight:700}
h1{font:600 clamp(30px,5vw,50px)/1.25 Georgia,"Songti SC",serif;margin:8px 0 10px;letter-spacing:-.02em}
.sub{color:var(--muted);max-width:680px;margin:0}
form{display:flex;gap:10px;background:var(--card);padding:10px;border:1px solid var(--line);border-radius:15px;box-shadow:0 8px 30px #17282008;margin-top:22px}
input{flex:1;min-width:0;border:0;outline:0;background:transparent;padding:10px 12px;font:inherit}
button{border:0;background:var(--accent);color:white;padding:11px 22px;border-radius:9px;font:inherit;cursor:pointer}
button:disabled{opacity:.55;cursor:wait}select{border:0;background:transparent;color:var(--muted);font:14px inherit}
.status{font-size:13px;color:var(--muted);min-height:28px;padding:12px 4px}.result{background:var(--card);border:1px solid var(--line);border-radius:13px;margin-top:12px;padding:22px}
.cov{background:var(--warn-bg);color:var(--warn);border-radius:10px;padding:12px 15px;font-size:13px;margin-top:10px}
.meta{display:flex;flex-wrap:wrap;gap:8px;align-items:center;font-size:12px;color:var(--accent)}.badge{padding:2px 8px;border-radius:999px;background:var(--soft);font-size:11px;font-weight:600}.badge.si{background:#e3edf8;color:#1b4f82}.badge.pre{background:var(--warn-bg);color:var(--warn)}
.result h2{font:600 19px/1.45 Georgia,"Songti SC",serif;margin:8px 0 10px}
.abstract{font-family:Georgia,"Songti SC",serif;font-size:15.5px;line-height:1.8}.ref{font-size:12px;color:var(--muted);margin-top:14px;overflow-wrap:anywhere}
.ref a{color:var(--accent)}.warn{font-size:12px;color:var(--warn);margin-top:8px}details{margin-top:10px}summary{font-size:12px;cursor:pointer;color:var(--muted)}.empty{color:var(--muted);padding:40px 6px}
footer{margin-top:42px;padding-top:14px;border-top:1px solid var(--line);font-size:12px;color:var(--muted)}
@media(max-width:560px){main{padding-top:30px}.result{padding:17px}form{gap:4px}button{padding:11px 16px}}
</style>
<main><header><div class="eyebrow">ELECTROCAT 1.2 · 本地主库 · 只读</div><h1>电催化知识库</h1>
<p class="sub">CO₂RR 固液界面论文、补充材料（SI）与官方软件手册离线只读检索。</p></header>
<form id="f"><input id="q" aria-label="检索问题" autocomplete="off" placeholder="例如：双电层模型怎么算零电荷电势 PZC / VASPsol LSOL EB_K"><select id="scope" aria-label="资料类型"><option value="all">全部资料</option><option value="paper">只看论文</option><option value="manual">只看手册</option><option value="tutorial">只看教程</option></select><button id="go">检索</button></form>
<div id="status" class="status" role="status"></div><div id="out"></div>
<footer>本机只读离线入口 · 无写入/无联网 · 数值与版本请回原文核对</footer></main>
<script>
const $=s=>document.querySelector(s), form=$('#f'), out=$('#out'), statusEl=$('#status'), button=$('#go');
function esc(x){return String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function safeUrl(x){try{const u=new URL(x);return ['https:','http:'].includes(u.protocol)?u.href:''}catch{return ''}}
function render(r){out.innerHTML='';
 if(r.coverage){const c=r.coverage;const gap=(c.publisher_si_gaps||[]).map(g=>`${g.prefix}(${g.papers_with_si}/${g.total_papers})`).join(', ');
  const div=document.createElement('div');div.className='cov';
  div.textContent=`样本口径：范围内 ${c.scope_papers} 篇论文（含 SI ${c.scope_papers_with_si} 篇）· 目标字段有候选 ${c.papers_with_target_field} 篇 · 命中 ${c.matched_unique_papers} 篇 / ${c.matched_rows_total} 条未核验候选`+(gap?` · 缺 SI 出版社：${gap}`:'');
  out.appendChild(div)}
 if(!r.evidences?.length){out.innerHTML+=`<p class="empty">${esc(r.note||'未找到足够可靠的证据，请尝试补充体系、晶面或方法名称。')}</p>`;return}
 r.evidences.forEach((e,i)=>{const card=document.createElement('article');card.className='result';
  if(e.field&&!e.block_id){const loc=e.locator?.label||`第 ${e.source_page??'—'} 页`;
   card.innerHTML=`<div class="meta">${String(i+1).padStart(2,'0')} / 参数候选 · ${esc(e.field)}${e.is_si?'<span class="badge si">补充材料 SI</span>':''}${e.is_preprint?'<span class="badge pre">预印本</span>':''}</div><h2>${esc(e.title||'未命名资料')}</h2><p class="abstract"><b>${esc(e.value)}${e.unit?' '+esc(e.unit):''}${e.ref_electrode?' vs '+esc(e.ref_electrode):''}</b> — ${esc(e.quote||'')}</p><div class="ref">${esc([e.work_doi||e.work_id,e.year&&`${e.year}`,loc].filter(Boolean).join(' · '))}</div>`;out.appendChild(card);return}
  const label=e.source_type==='paper'?'论文':e.source_type==='manual'?'手册':'教程';
  const loc=e.locator?.label||(e.text_source==='pmc_xml'?`XML 章节：${e.section||'—'}`:`第 ${e.page??'—'} 页${e.section?' · '+e.section:''}`);
  const badges=(e.is_si?'<span class="badge si">补充材料 SI</span>':'')+(e.is_preprint?'<span class="badge pre">预印本</span>':'')+(e.local_file_version==='accepted_manuscript'?'<span class="badge pre">接收稿</span>':'');
  const url=safeUrl(e.work_doi?`https://doi.org/${e.work_doi}`:e.source_url);
  const vw=e.version_warning?`<div class="warn">${esc(e.version_warning)}</div>`:'';
  card.innerHTML=`<div class="meta"><span>${String(i+1).padStart(2,'0')} / ${label}</span>${badges}<span>${esc(loc)}</span></div><h2>${esc(e.title||'未命名资料')}</h2><p class="abstract">${esc(e.text)}</p>${vw}<div class="ref">${esc([e.authors,e.journal,e.year&&`${e.year}`,e.evidence_file].filter(Boolean).join(' · '))}${url?` · <a target="_blank" rel="noopener noreferrer" href="${esc(url)}">查看出处</a>`:''}</div><details><summary>定位信息</summary><div class="ref">证据块 ${esc(e.block_id)} · 分数 ${esc(Number(e.score||0).toFixed(3))} · 版本 ${esc(e.local_file_version||'unverified')}</div></details>`;
  out.appendChild(card)})}
form.onsubmit=async ev=>{ev.preventDefault();const query=$('#q').value.trim();if(!query)return;button.disabled=true;statusEl.textContent='正在检索…';out.innerHTML='';
 try{const scope=$('#scope').value;const res=await fetch('/api/search?q='+encodeURIComponent(query)+'&scope='+scope);const r=await res.json();if(!res.ok||r.error)throw Error(r.error||'检索服务暂时不可用');statusEl.textContent=`模式：${r.mode} · 匹配度：${r.confidence} · ${r.evidences.length} 条结果`;render(r)}catch(e){statusEl.textContent='检索失败：'+e.message}finally{button.disabled=false}};
const initial=new URLSearchParams(location.search);if(initial.get('q')){$('#q').value=initial.get('q');const sc=initial.get('scope');if(['paper','manual','tutorial'].includes(sc))$('#scope').value=sc;form.requestSubmit()}
</script></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        return

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                         "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            return self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        if u.path == "/health":
            with SEARCH_LOCK, snapshot(False) as store:
                payload = {"ok": True, "readonly": True, "version": store.release, "vector_index": store.index.health()}
            return self._send(200, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json")
        if u.path != "/api/search":
            return self._send(404, b'{"error":"not found"}', "application/json")
        if not self.client_address or self.client_address[0] != "127.0.0.1":
            return self._send(403, b'{"error":"local access only"}', "application/json")
        q = parse_qs(u.query).get("q", [""])[0].strip()
        scope = parse_qs(u.query).get("scope", ["all"])[0]
        if not q or len(q) > 500:
            return self._send(400, '{"error":"请输入不超过 500 字符的问题"}'.encode(), "application/json")
        filters = {"doc_type": scope} if scope in {"paper", "manual", "tutorial"} else None
        try:
            with SEARCH_LOCK, snapshot(False) as store:
                result = annotate(search_kb(store, q, filters=filters), store)
                result["library_version"] = store.release
            return self._send(200, json.dumps(result, ensure_ascii=False).encode("utf-8"), "application/json")
        except Exception:
            traceback.print_exc(file=sys.stderr)
            sys.stderr.flush()
            return self._send(500, '{"error":"检索服务发生内部错误，请查看服务日志"}'.encode(), "application/json")


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    print("Read-only search: http://127.0.0.1:8765/", flush=True)
    server.serve_forever()
