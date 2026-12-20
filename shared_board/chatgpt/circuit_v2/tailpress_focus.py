"""A selected transported visit. Recreate the complete visual trace offline.
The three earlier streams are scanned separately before all language runs finish.
"""
from pathlib import Path
from hashlib import sha256
import sys
import argparse
import json
import base64
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

from quarto_focus import (reconstruct,BASE,UPPER,atlas,ALL,signature,save,subjects,
                      load_log,digest,LOCK,index)
from tailpress_run import place,folder,where
from quarto_match import (lessons,lp,words,matches,positions,SOURCES,key)
from imprint import recover

TAG="balladlarge"
SEED=1
COURSE="spindle"
CASE=3


def info(root):
    subject=list(subjects())[CASE]
    here=place(root,TAG,SEED,COURSE)
    cfg=load_log(here/"settings.json")
    ref=where(root,TAG,SEED,COURSE)
    note=here/("case"+str(CASE)+".json")
    new=load_log(note)
    old=folder(root,TAG,SEED,COURSE,"live")
    prior=load_log(old/note.name)
    assert cfg["cases"]==LOCK and new["setup"]==signature(cfg) and new["i"]==CASE
    assert new["source"]==digest(ref/("select"+str(CASE)+".json"))
    assert cfg["revision"]=="select" and cfg["authorized"]==signature(load_log(ref/"settings.json"))
    assert prior["setup"]==signature(load_log(old/"settings.json"))
    queries={}
    counts={}
    for v,directory,doc in (("old",old,prior),("new",here,new)):
        action=load_log(directory/("replay"+str(CASE)+".json"))
        assert digest(directory/note.name)==action["stamp"]
        p=directory/(index(subject,"draft")+".private")
        r=doc["rows"][0]
        assert r["delivered"] and r["text"]==digest(p)==r["control"]["text"]
        seq=words(p.read_bytes().decode("ascii"))
        queries[v]=seq
        assert len(seq)==doc["physical"]["words"]
        copies=set()
        dup=0
        for j in range(7,len(seq)):
            s=tuple(seq[j-7:j+1])
            dup+=s in copies
            copies.add(s)
        counts[v]=dict(words=len(seq),exact=seq.count(subject["name"].lower()),
              fragment=seq.count("tove"),duplicate_windows=dup,total_windows=max(0,len(seq)-7),
              characters=r["ink"],dropped=r["dropped"],draft_ticks=r["ticks"]+r["used"],
              earlier=sum(t["complete"] for t in doc["rows"][1:4]),
              follow=sum(t["complete"] for t in doc["rows"][4:]),
              checked=digest(directory/note.name),draft=digest(p))
    return here,new,subject,queries,counts


def code():
    return {k:digest(Path(__file__).with_name(k)) for k in
            ("tailpress_focus.py","quarto_focus.py","quarto_focus.html","tailpiece_match.py",
             "quarto_match.py","imprint.py","letterprint.py")}


def review(root):
    home,doc,d,queries,counts=info(root)
    bank,letter=atlas(root)
    out=root/"v2tailpressfocus"
    out.mkdir(exist_ok=True)
    settings=dict(seed=SEED,course=COURSE,i=CASE,family=TAG,counts=counts,font=letter,
                  cases=LOCK,code=code())
    save(out/"settings.json",settings)
    scenes=reconstruct(bank,home,doc,d)
    source={}
    for k in (COURSE,"refrain","orchard"):
        p=out/(k+".json")
        source_id=digest(root/("v2"+k+"data"+str(SEED))/"stream.u16")
        if not p.is_file():
            begin=time.monotonic()
            vectors,lines,size=lp.spans(queries,lessons(root,SEED,k))
            store0={v:positions(u) for v,u in vectors.items()}
            save(p,dict(settings=signature(settings),size=size,lines=lines,source=source_id,
                         positions=store0,seconds=time.monotonic()-begin))
        r=load_log(p)
        assert r["settings"]==signature(settings) and r["source"]==source_id
        old=load_log(root/("v2quartomatch"+str(SEED))/(k+".json"))
        assert old["rows"][key(COURSE,TAG,SEED,CASE,"physical")]==r["positions"]["old"]
        ys={v:recover(q,len(queries[v])) for v,q in r["positions"].items()}
        assert set(ys)=={"new","old"}
        source[k]=ys
        print(k,r["lines"],r["size"],matches(ys["new"]),flush=True)
    spans=source[COURSE]["new"]
    m=matches(spans)
    results={}
    for v in ("old","new"):
        combined=list(map(max,*(source[k][v] for k in SOURCES)))
        results[v]=matches(combined)
    evidence=dict(family=TAG,seed=SEED,course=COURSE,i=CASE,settings=signature(settings),
           scans={k:digest(out/(k+".json")) for k in SOURCES},full=results,
           words=len(spans),frames=sum(len(r["checks"]) for r in scenes if r),
           steps=sum(s["n"] for s in scenes if s),complete=sum(s["complete"] for s in scenes if s),**m)
    save(out/"result.json",evidence)
    print("combined",results,evidence["steps"],evidence["frames"],flush=True)
    return dict(info=evidence,scenes=scenes,stages=list(ALL),lead=d["name"],item=d["item"],
         other=d["other"],foil=d["foil"],job=d["job"],through=doc["physical"],
         marks="".join(str(int(x)) for x in lp.coverage(spans)),comparison=counts,
         base=BASE,upper=UPPER,glyphs=base64.b64encode((255-bank[:2]).astype(np.uint8).tobytes()).decode())


def template():
    html=Path(__file__).with_name("quarto_focus.html").read_text(encoding="utf8")
    title="Circuit studies / Visual writing"
    assert html.count(title)==1
    html=html.replace(title,"Circuit studies / Word endings")
    tag='put("intro",'
    start=html.index(tag)
    end=html.index("\n",start)
    text='put("intro","Selective word endings. Earlier the same request produced "+data.comparison.old.fragment+" short forms and no full name. This run typed "+data.comparison.new.exact+" full names. Use Check the evidence to compare source matches.");'
    html=html[:start]+text+html[end:]
    node='put("summary",'
    cut=html.index("\n",html.index(node))
    note=r'''
 const s=document.createElement("p");s.className="sub";
 const a=data.info.full.old,b=data.info.full.new;
 const past=data.comparison.old,now=data.comparison.new;
 s.textContent="Across three recent practice streams, "+num(a.match8)+" of "+num(past.words)+" earlier words and "+num(b.match8)+" of "+num(now.words)+" revised words fell in exact matches of eight or more. The longest revised run was "+b.longest+" words. The draft tab marks the immediate SPINDLE course only. This visit was selected after seeing the spelling improvement.";
 id("summary").after(s);
'''
    return html[:cut]+note+html[cut:]


def build(root):
    directory=(root/"private_readings").resolve()
    assert directory.is_dir() and directory.parent==root.resolve()
    assert not directory.is_relative_to(Path(__file__).resolve().parent)
    file=directory/"tovek_replay.html"
    assert not file.is_symlink()
    data=review(root)
    page=template()
    assert page.count("__DATA__")==1
    raw=json.dumps(data,ensure_ascii=True,separators=(",",":")).replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
    body=page.replace("__DATA__",raw).encode()
    if file.exists():
        assert file.read_bytes()==body
    else:
        with file.open("xb") as f:
            f.write(body)
    print(len(body),sha256(body).hexdigest(),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    build(cli.parse_args().root)
