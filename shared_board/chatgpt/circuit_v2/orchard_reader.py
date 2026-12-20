"""Offline reading aid for completed ORCHARD source audits. Never includes training passages."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from orchard_cases import extra,mark,PROMPTS
from orchard_match import code as scan_program,digest,lp,SOURCES,ARMS,drafts,recover
from orchard_run import assess,program,EXTRA,ALL
from orchard_scores import examine
from orchard_echo_scores import describe
from spindle_reader import DISPLAY,load
from spindle_cases import works,REPLIES,IDEAS,TYPES,STRINGS,lock
from spindle_run import code as parent_program


def locations(root,seed):
    receipts={}
    for phase in ALL:
        _,part=drafts(root,phase,seed)
        receipts.update(part)
    assert len(receipts)==48
    places={}
    for course in SOURCES:
        doc=load(root/("v2orchardmatch"+str(seed))/(course+".json"))
        source=root/("v2"+course+"data"+str(seed))/"stream.u16"
        assert doc["plan"]==dict(code=scan_program(),seed=seed,views=list(ALL),reserve=mark(),
                                 receipts=receipts,test=lock(),source=digest(source))
        places[course]=doc["rows"]
    return places


def panel(root,phase,arm,seed,k):
    original=phase=="original" and k not in EXTRA
    base="v2spindleafter" if original else "v2orchard"+phase
    folder=root/(base+arm+str(seed))
    record=folder/"settings.json"
    cfg=load(record)
    if original:
        assert cfg["program"]==parent_program()
    else:
        assert cfg["phase"]==phase and cfg["program"]==program() and cfg["supplement"]==mark()
    assert cfg["choices"]==lock() and cfg["seed"]==seed and cfg["version"]+cfg["model"]==arm+str(seed)
    meta=load(folder/(k+".json"))
    raw=folder/(k+".private")
    assert meta["config"]==digest(record) and meta["sha256"]==digest(raw)
    block=load(raw)
    assert meta["rows"]==assess(k,block)
    assert len(block)==12 and all(8<=piece<4096 for example in block
                                   for reply in example.values() for piece in reply["ids"])
    return block,meta["rows"]


def cell(record,prompt,target,ok):
    return [prompt,record["text"],target,ok,record["reason"]]


def samples(root,seed):
    places=locations(root,seed)
    for phase in ALL:
        course="spindle" if phase=="original" else "orchard"
        for arm in ARMS:
            controls={k:panel(root,phase,arm,seed,k) for k in TYPES}
            for task in (*IDEAS,*EXTRA):
                block,metrics=panel(root,phase,arm,seed,task)
                scenes=extra if task in EXTRA else works
                mode=task.removeprefix("x")
                before,job,object_now,name_now=PROMPTS if task in EXTRA else STRINGS
                for j,d in enumerate(scenes()):
                    detail,a=block[j],metrics[j]
                    key="_".join([phase,arm,task,str(j)])
                    span=examine(a,places,key,course)
                    n=a["nwords"]
                    masks=[lp.coverage(recover(places[s][key],n)) for s in (course,"refrain")]
                    flags="".join(str(int(x)+2*int(y)) for x,y in zip(*masks,strict=True))
                    assert len(flags)==n and sum(v!="0" for v in flags)==span["union8"]
                    echo=describe(d,mode,detail,a)
                    expected=[d["obj"],d["job"],"OK",d["alt"],d["name"],"OK",d["obj"],d["name"]]
                    questions=[before,job,d["change"],object_now,name_now,d["sham"],object_now,name_now]
                    qa=[cell(detail[r],q,t,a["get_"+r]) for r,q,t in zip(REPLIES,questions,expected,strict=True)]
                    other=[]
                    if task in IDEAS:
                        for k,t in zip(TYPES,["wait",d["job"]+" "+d["obj"],"Ask about length",d["alt"]],strict=True):
                            replies,evidence=controls[k]
                            other.append(cell(replies[j]["reply"],d[k],t,evidence[j]["passed"]))
                    passed=span["strict"] if mode=="long" else a["through"]
                    yield dict(seed=seed,phase=phase,arm=arm,kind=task,j=j,ask=d[mode],
                            s=detail["draft"]["text"],end=detail["draft"]["reason"],name=d["name"],
                            obj=d["obj"],alt=d["alt"],job=d["job"],qa=qa,controls=other,echo=echo,
                            marks=flags,span=span,ok=passed,a=a)


def build(root,seeds,title):
    assert title.isidentifier() and title.isascii() and len(title)<45
    assert len(seeds)==len(set(seeds))
    data=[r for i in seeds for r in samples(root,i)]
    assert len(data)==len(ALL)*len(seeds)*192
    payload=json.dumps(dict(fields=DISPLAY,phases=ALL,seeds=seeds,rows=data),
                       separators=(",",":"),ensure_ascii=True,allow_nan=False)
    template=Path(__file__).with_name("orchard_reader.html").read_text(encoding="utf8")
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
    cli.add_argument("--seeds",nargs="+",type=int,choices=(1,2,3),default=[1,2,3])
    args=cli.parse_args()
    build(args.root,args.seeds,args.name)
