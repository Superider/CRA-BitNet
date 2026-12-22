"""Generate the standalone Q100 results page from the comparison and native review."""
import csv
from html import escape
from pathlib import Path
import sys

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TRA-Q100 | BitNet capability retention</title>
<style>
*{box-sizing:border-box}body{max-width:1120px;margin:auto;padding:30px 20px;color:#183338;background:#f6f8f6;font:16px/1.5 system-ui}
header{letter-spacing:.14em;color:#306d61;font-size:.8rem;font-weight:bold}h1{font-size:clamp(26px,4vw,40px);margin:8px 0}
table{border-collapse:collapse;width:100%;background:white}td,th{text-align:left;padding:9px;border-bottom:1px solid #d9e4df;white-space:nowrap}
section{overflow:auto}nav{display:flex;gap:8px;flex-wrap:wrap;padding:16px 0;background:#f6f8f6;position:sticky;top:0}
input,select{font:inherit;padding:8px;border:1px solid #b3cbc3;border-radius:8px;max-width:100%}input{flex:1}
article{border-left:4px solid #34866c;background:white;margin:12px 0;padding:14px 18px;overflow-wrap:anywhere}
article.fail{border-color:#ba542f}small{font-weight:600;color:#356955}.fail small{color:#994923}
h3{font-size:1.06rem;margin:.35rem 0}p{margin:.45rem 0}summary{cursor:pointer;color:#325984}
</style>
<header>TRA / Q100 &nbsp; &middot; &nbsp; VERSION 1</header>
<h1>BitNet capability retention</h1>
<p>100 independent questions, 25 per domain. Strict short-answer grades. Losses and gains are relative to native I2_S. Select a stage below to inspect its answers.</p>
<section><table>TABLE</table></section>
<nav><select id="stage" aria-label="Stage">STAGES</select><select id="domain" aria-label="Domain"><option value="">All domains</option>DOMAINS</select>
<select id="status" aria-label="Filter"><option value="">All results</option><option value="fail">Incorrect</option><option value="lost">Lost</option><option value="gain">Gained</option><option value="diff">Changed text</option></select>
<input type="search" placeholder="Find a question" aria-label="Search"></nav>
<div id="total" aria-live="polite"></div>
CARDS
<script>
const [stage,domain,status,search]=document.querySelectorAll('select,input');
function update(){
 let n=0;
 for(const card of document.querySelectorAll('article')){
  const picked=card.querySelectorAll('p.response')[stage.selectedIndex];
  for(const p of card.querySelectorAll('p.response'))p.hidden=p!==picked;
  const fail=picked.dataset.grade==='0';
  const tags=[fail?'fail':'',fail&&card.dataset.base==='1'?'lost':'',!fail&&card.dataset.base==='0'?'gain':'',picked.dataset.diff==='1'?'diff':''];
  card.classList.toggle('fail',fail);
  card.hidden=!!((domain.value&&domain.value!==card.dataset.domain)||(status.value&&!tags.includes(status.value))||!card.textContent.toLowerCase().includes(search.value.toLowerCase()));
  if(!card.hidden)n++;
 }
 document.querySelector('#total').textContent=n+' questions shown';
}
document.addEventListener('input',update);stage.selectedIndex=stage.options.length-1;update();
</script></html>"""


def render(folder,native):
    with (folder/"matrix.csv").open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    with (native/"grades.csv").open(encoding="utf8") as f:
        reasons={r["id"]:r["reason"] for r in csv.DictReader(f)}
    stages=[col[:-7] for col in rows[0] if col.endswith("_answer")]
    domains=list(dict.fromkeys(r["domain"] for r in rows))
    labels=dict(native="Native I2_S",cra5="CRA5",reuse="Table reuse",prompt8="Prompt tile 8",decode64="TRA-C3 decode 64")
    def label(s):
        return escape(labels.get(s,s))
    header=["Stage",*domains,"Total","Lost","Gained"]
    table="<tr>"+"".join(f"<th>{escape(c)}</th>" for c in header)+"</tr>"
    for s in stages:
        grades=[int(r[s+"_correct"]) for r in rows]
        delta=[v-int(r["native_correct"]) for v,r in zip(grades,rows)]
        counts=[sum(v for v,r in zip(grades,rows) if r["domain"]==d) for d in domains]
        table+="<tr>"+"".join(f"<td>{v}</td>" for v in [label(s),*counts,sum(grades),delta.count(-1),delta.count(1)])+"</tr>"
    cards=[]
    for r in rows:
        q=escape(r["id"])
        d=escape(r["domain"])
        parts=[f'<article data-domain="{d}" data-base="{r["native_correct"]}"><small>{q} / {d}</small>',
               f'<h3>{escape(r["question"])}</h3><p>Key &middot; {escape(r["key"])}</p>']
        for s in stages:
            value=r[s+"_answer"]
            grade=r[s+"_correct"]
            diff=int(value!=r["native_answer"])
            mark="Correct" if grade=="1" else "Incorrect"
            parts.append(f'<p class="response" data-grade="{grade}" data-diff="{diff}"><b>{label(s)} / {mark}</b> &middot; {escape(value)}</p>')
        if reasons[q]:
            parts.append(f'<details><summary>Native grading note</summary>{escape(reasons[q])}</details>')
        cards.append("".join(parts)+"</article>")
    text=PAGE.replace("TABLE",table).replace("STAGES","".join(f"<option>{label(s)}</option>" for s in stages))
    text=text.replace("DOMAINS","".join(f"<option>{escape(d)}</option>" for d in domains))
    (folder/"report.html").write_text(text.replace("CARDS","\n".join(cards)),encoding="utf8")


if __name__=="__main__":
    render(Path(sys.argv[1]),Path(sys.argv[2]))
