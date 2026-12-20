"""DAYBOOK. Build a private, offline reader only from verified action tapes."""
import argparse
import json
import re
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))

from daybook_cases import TRIALS,subjects,lock,TYPES,PATH
from daybook_evidence import read,proof,verify
from keyway_world import BASE,UPPER,atlas
from longhand import packed


def request(d,part):
    if part in TYPES:
        return {"wait":"wait","topic":d["job"]+" "+d["obj"],"clarify":"a question about length"}[part]
    if part=="draft":
        return "A story about "+d["name"]+", a "+d["job"]+", and a "+d["obj"]
    return dict(item=d["obj"],job=d["job"],change_ack="OK",change_prop=d["alt"],
                change_name=d["name"],sham_ack="OK",sham_prop=d["obj"],sham_name=d["name"])[part]


def readvisit(root,bank,signature,arm,i,mode,index):
    d=list(subjects())[index]
    suffix=arm+str(i)
    physical=root/("v2daybookdesk"+suffix)
    direct=root/("v2daybookafter"+suffix)
    cfg=read(physical/"settings.json")
    other=read(direct/"settings.json")
    assert cfg["cases"]==other["cases"]==lock()
    assert cfg["arm"]==other["arm"]==arm and cfg["seed"]==other["seed"]==i
    assert cfg["model"]==other["model"] and cfg["program"]==other["program"] and cfg["bank"]==signature
    proposed,ideal,_=verify(direct,d,mode)
    actions,actual,film=verify(physical,d,mode,bank,True)
    rows=[]
    for part,r in actions.items():
        g=film.get(part)
        if g is None:
            continue
        g["trace"]=packed(g.pop("frames"))
        g.update(expected=request(d,part),meaning=bool(r["correct"]),
                 safe=bool(r["clean"]),same=bool(not proposed[part]["missing"] and
                    r["submitted"]==proposed[part]["submitted"] and ideal[part]==actual[part]),
                 words=len(re.findall(r"[a-z]+(?:'[a-z]+)?",g["text"].lower())),retries=r["retries"])
        rows.append(g)
    return dict(kind=mode,index=index,who=d["name"],role=d["job"],first=d["obj"],second=d["alt"],
                model=cfg["model"]["sha256"],temperature=cfg["temperature"],assigned=len(actions),turns=rows)


def build(root,dest,arm,i,indices,withlong):
    assert re.fullmatch("[a-z0-9_]{2,50}",dest)
    bank,sig=atlas(root)
    views=[readvisit(root,bank,sig,arm,i,"short",j) for j in indices]
    if withlong:
        views.insert(0,readvisit(root,bank,sig,arm,i,"long",0))
    assert all(v["turns"] for v in views)
    title={"bareballadlarge":"52M circuit","onceballadlarge":"52M circuit with extra memory",
           "barebriefbase":"5M circuit","bareequalres":"5M GRU"}[arm]
    data=dict(groups=views,lower=BASE,upper=UPPER,ink=[packed(255-bank[j]) for j in (0,1)],
              model=title,seed=i)
    js=json.dumps(data,separators=(",",":"),ensure_ascii=True).replace("<","\\u003c")
    template=Path(__file__).with_name("daybook_reader.html").read_text(encoding="utf8")
    assert template.count("__PAYLOAD__")==1
    html=template.replace("__PAYLOAD__",js).encode("utf8")
    out=root/"private_readings"/(dest+".html")
    assert out.resolve().is_relative_to((root/"private_readings").resolve())
    assert not out.resolve().is_relative_to(Path(__file__).resolve().parent) and not out.is_symlink()
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        assert out.read_bytes()==html
    else:
        with out.open("xb") as f:
            f.write(html)
    flat=[q for v in views for q in v["turns"]]
    print(dest,len(views),len(flat),sum(q["n"] for q in flat),sum(q["meaning"] for q in flat),
          sum(q["same"] for q in flat),sum(len(q["checks"]) for q in flat),len(html),proof(html))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("name")
    p.add_argument("arm",choices=TRIALS)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("--visits",nargs="+",type=int,choices=range(12),default=list(range(12)))
    p.add_argument("--long",action="store_true")
    a=p.parse_args()
    build(a.root,a.name,a.arm,a.seed,a.visits,a.long)
