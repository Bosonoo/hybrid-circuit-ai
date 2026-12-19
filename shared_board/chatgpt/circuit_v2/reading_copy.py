"""Generate a private, inert, local reader for a single archived synthetic topic.

Includes only the frozen requests, unaltered model output, grader totals and
marked word spans. Never puts raw practice samples, personal captures or
reference answers into a model. No external links, JavaScript or network.
"""
import argparse
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_stream import digest
from vellum_cases import tests,TOPICS,TASKS
from vellum_scores import score
from vellum_overlap import score as reuse
from overlap_grade import files
import report

THEME="""
:root{--paper:#f5f2e9;--ink:#20333a;--light:#647072;--accent:#026455}
*{box-sizing:border-box}
body{background:var(--paper);color:var(--ink);margin:0;font:17px/1.62 system-ui,sans-serif}
main{max-width:880px;margin:auto;padding:40px clamp(18px,6vw,58px)}
header{border-top:4px solid var(--ink);border-bottom:1px solid #adb6ae;padding:16px 0 24px}
.small,summary,nav{font:600 13px/1.4 system-ui,sans-serif;letter-spacing:.075em;color:var(--accent)}
h1,h2{font:normal 42px/1.18 Georgia,serif;letter-spacing:-.024em;margin:20px 0 10px}
h2{font-size:29px}
nav{display:flex;gap:10px 18px;flex-wrap:wrap;margin-top:18px}
a{color:inherit;text-underline-offset:5px}
.sub,footer{font-size:14px;color:var(--light)}
section{margin-top:33px;padding-bottom:12px;border-bottom:1px solid #bdc2bc}
aside{padding:12px 17px;border-left:3px solid var(--accent);background:#e6eee7;margin:16px 0}
.prose{font:20px/1.69 Georgia,serif;white-space:pre-wrap;overflow-wrap:anywhere;max-width:66ch;margin:24px auto 28px}
mark{background:#f2dcaa;color:inherit;border-radius:2px}
#plain:checked~article mark{background:none}
code{overflow-wrap:anywhere;font-size:13px}
label{cursor:pointer;font-size:14px}
footer{margin-top:22px}
@media print{body{background:white}nav,label,input{display:none}main{padding:0}section{break-inside:auto}}
"""


def marked(body,ranges):
    words=list(re.finditer(r"[a-z]+",body,re.I|re.ASCII))
    intervals=sorted((a,b) for spans in ranges.values() for a,b in spans)
    merged=[]
    for a,b in intervals:
        if not (0<=a<=b-12 and b<=len(words)):
            raise ValueError("bad word range")
        if merged and a<=merged[-1][1]:
            merged[-1][1]=max(merged[-1][1],b)
        else:
            merged.append([a,b])
    cursor=0
    view=[]
    for a,b in merged:
        first,last=words[a].start(),words[b-1].end()
        view.extend([escape(body[cursor:first]),"<mark>",escape(body[first:last]),"</mark>"])
        cursor=last
    view.append(escape(body[cursor:]))
    return "".join(view)


def evidence(name,index,archive):
    hits={}
    for src in sorted(report.DATA.glob("v2velreuse*/reuse.json")):
        doc=json.loads(src.read_bytes())
        assert doc["window"]==12
        for it in doc["items"]:
            if name!=it["run"]:
                continue
            assert it["source"]==archive and set(it["shards"])==set(it["audits"])
            for row in it["rows"]:
                if row["topic"]==index:
                    assert hits.setdefault(row["style"],row)==row
    assert set(hits)=={"long","short"},"run the practice overlap check first"
    return hits


def page(name,index):
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    file=files(name)
    source=file.with_name("vellum_"+name+".json")
    archive=digest(source)
    fit=json.loads(file.read_bytes())
    answers=json.loads(source.read_bytes())
    rows,_=score(name,answers,fit,codec)
    grades={x["request"]:x for x in rows if x["index"]==index}
    texts={k:codec.decode([v-8 for v in answers["results"][k][index]["text"]]) for k in grades}
    reuse_table=evidence(name,index,archive)
    prompts=dict(zip((*TASKS,"follow"),list(tests())[index],strict=True))
    title=escape(TOPICS[index][0])+" · Circuit V2"
    size=fit["plan"]["config"]["count"]
    labels={"long":"Long story","short":"Short story","ask":"Discuss first","list":"Packing list",
            "follow":"After the long draft"}
    nav="".join(f'<a href="#{key}">{text}</a>' for key,text in labels.items())
    content=[]
    for k,heading in labels.items():
        body=texts[k]
        measure=grades[k]
        tag=answers["results"][k][index]["reason"]
        caption=f'{measure["n"]:,} words · {tag}'
        marks={}
        if k in reuse_table:
            entry=reuse_table[k]
            marks=entry["matches"]
            seen=reuse(entry["n"],marks)
            caption+=f' · {seen["overlap"]:,} of {seen["words"]:,} positions in practice matches · longest {seen["max12"]} words'
        rec="Same state after long draft" if k=="follow" else "Fresh history"
        content.append(f'<section id="{k}"><div class="small">{rec.upper()}</div>'
                       f'<h2>{heading}</h2><aside>{escape(prompts[k])}</aside><div class="sub">{caption}</div>'
                       f'<div class="prose">{marked(body,marks)}</div></section>')
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>{THEME}</style></head><body><main><header><div class="small">CIRCUIT V2 &nbsp; / &nbsp; DEVELOPMENT READING</div>
<h1>{title}</h1><div>{name} &nbsp;·&nbsp; {size:,} parameters &nbsp;·&nbsp; topic {index+1} of 12</div>
<nav>{nav}</nav></header><p>Unedited output from the circuit's direct text port. Each prompt starts independently,
except the last question, which resumes the long draft. No writing app was involved.</p>
<p class="sub">In the two drafts, <mark>amber</mark> marks exact runs of twelve or more words also found in the
practice collection. That scan counts alphabetic words and ignores case and punctuation. Story lengths
use a different word count. A passage without a match can still borrow a plot or wording.</p>
<input id="plain" type="checkbox"><label for="plain"> Hide the highlighting</label>
<article>{''.join(content)}</article><footer>Private review copy · synthetic conversation · development only<br>
Recorded output SHA-256 &nbsp; <code>{archive}</code><br>Model SHA-256 &nbsp; <code>{answers["weights"]}</code></footer>
</main></body></html>"""


def render(name,index):
    root=report.DATA/"private_readings"
    if root.is_symlink() or report.HERE in root.resolve().parents:
        raise ValueError("private, separate directory required")
    doc=page(name,index)
    root.mkdir(exist_ok=True)
    target=root/(name+"_"+str(index+1)+".html")
    raw=doc.encode("utf-8")
    if target.exists():
        if target.is_symlink() or target.read_bytes()!=raw:
            raise FileExistsError("leave earlier material intact")
    else:
        with target.open("xb") as f:
            f.write(raw)
    print(target.name,len(raw),sha256(raw).hexdigest())


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("topic",type=int,choices=range(1,len(TOPICS)+1))
    args=cli.parse_args()
    render(args.name,args.topic-1)
