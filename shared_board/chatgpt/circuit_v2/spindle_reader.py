"""A private offline comparison. Reads only already measured answers. No network or models."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from spindle_cases import works,REPLIES,IDEAS,TYPES,QUESTION,JOB,PROP,NAME,lock
from spindle_run import assess,code
from spindle_match import (drafts,SOURCES,ARMS,statistics,recover,lp,digest,code as match_program)

DISPLAY={"barebriefbase":"5M circuit","bareequalres":"5M GRU",
         "bareballadlarge":"52M circuit","onceballadlarge":"52M with one read"}


def load(f):
    return json.loads(f.read_bytes())


def samples(root,seed,phase):
    _,receipts=drafts(root,phase,seed)
    locations={}
    for course in SOURCES:
        m=load(root/("v2spindlematch"+phase+str(seed))/(course+".json"))
        cfg=m["plan"]
        orig=root/("v2"+course+"data"+str(seed))/"stream.u16"
        assert cfg["code"]==match_program() and cfg["test"]==lock()
        assert cfg["seed"]==seed and cfg["phase"]==phase
        assert cfg["receipts"]==receipts and cfg["source"]==digest(orig)
        locations[course]=m["rows"]
    scenes=list(works())
    for arm in ARMS:
        folder=root/("v2spindle"+phase+arm+str(seed))
        settings=folder/"settings.json"
        cfg=load(settings)
        assert cfg["program"]==code() and cfg["choices"]==lock()
        assert cfg["seed"]==seed and arm+str(seed)==cfg["version"]+cfg["model"]
        reply={}
        evidence={}
        for task in (*IDEAS,*TYPES):
            proof=load(folder/(task+".json"))
            log=folder/(task+".private")
            assert proof["sha256"]==digest(log) and proof["config"]==digest(settings)
            block=load(log)
            assert proof["rows"]==assess(task,block)
            for j,d in enumerate(block):
                for k,x in d.items():
                    assert all(isinstance(i,int) and 8<=i<4096 for i in x["ids"])
            reply[task]=block
            evidence[task]=proof["rows"]
        for task in IDEAS:
            for j,d in enumerate(scenes):
                a=evidence[task][j]
                detail=reply[task][j]
                index=arm+"_"+task+"_"+str(j)
                n=a["nwords"]
                spans={s:locations[s][index] for s in SOURCES}
                overlaps=statistics(n,spans)
                mask=[lp.coverage(recover(spans[s],n)) for s in SOURCES]
                flags="".join(str(int(x)+2*int(y)) for x,y in zip(*mask,strict=True))
                assert len(flags)==n and sum(f!="0" for f in flags)==overlaps["union8"]
                def cell(record,prompt,target,ok):
                    return [prompt,record["text"],target,ok,record["reason"]]
                expected=[d["obj"],d["job"],"OK",d["alt"],d["name"],"OK",d["obj"],d["name"]]
                questions=[QUESTION,JOB,d["change"],PROP,NAME,d["sham"],PROP,NAME]
                qa=[cell(detail[r],q,t,a["get_"+r]) for r,q,t in zip(REPLIES,questions,expected,strict=True)]
                controls=[cell(reply[k][j]["reply"],d[k],t,evidence[k][j]["passed"]) for k,t in
                          zip(TYPES,["wait",d["job"]+" "+d["obj"],"Ask about length",d["alt"]],strict=True)]
                passed=bool(a["through"] and (task=="short" or overlaps["within"]))
                yield dict(seed=seed,phase=phase,arm=arm,kind=task,j=j,ask=d[task],
                           s=detail["draft"]["text"],end=detail["draft"]["reason"],name=d["name"],
                           obj=d["obj"],alt=d["alt"],job=d["job"],use=d["use"],qa=qa,
                           controls=controls,marks=flags,span=overlaps,ok=passed,a=a)


def build(root,phases,seeds,title):
    assert title.isidentifier() and title.isascii() and len(title)<45
    assert len(seeds)==len(set(seeds))
    data=[r for i in seeds for p in phases for r in samples(root,i,p)]
    assert len(data)==len(phases)*len(seeds)*96
    payload=json.dumps(dict(fields=DISPLAY,phases=phases,seeds=seeds,rows=data),
                       separators=(",",":"),ensure_ascii=True,allow_nan=False)
    template=Path(__file__).with_name("spindle_reader.html").read_text(encoding="utf8")
    assert template.count("/*DATA*/{}")==1
    payload=payload.replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
    text=template.replace("/*DATA*/{}",payload).encode("utf8")
    folder=root/"private_readings"
    folder.mkdir(exist_ok=True)
    out=folder/(title+".html")
    if out.exists():
        assert out.read_bytes()==text
    else:
        with out.open("xb") as f:
            f.write(text)
    print(title,len(data),sum(x["ok"] for x in data),len(text),sha256(text).hexdigest())


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    cli.add_argument("--both",action="store_true")
    cli.add_argument("--seeds",nargs="+",type=int,choices=(1,2,3),default=[1,2,3])
    args=cli.parse_args()
    build(args.root,["prior","after"] if args.both else ["prior"],args.seeds,args.name)
