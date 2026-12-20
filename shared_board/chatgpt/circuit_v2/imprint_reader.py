"""Build an offline private reading copy of each checked 52M response."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from imprint import (TRIALS,SCENES,TITLES,origin,context,recover,lp,words,code,digest)
from refrain_cases import grade,WHO,WHAT


def sample(trial,task,seed,j,meta,record,raw,details):
    example=SCENES[j]
    assert meta["sha256"]==details["replies"][task]
    s=raw["output"]["text"]
    n=len(words(s))
    key=f"{trial}_{task}_{j}"
    spans=[recover(b["lengths"][key],n) for b in details["sources"].values()]
    marks=lp.coverage(list(map(max,zip(*spans,strict=True))))
    qa=[]
    for name in ("output","item","name"):
        qa.extend([raw[name]["text"],raw[name]["reason"]])
    assessed=grade(example,task,*qa)
    assert all(record[k]==v for k,v in assessed.items())
    assert n==len(marks)
    return dict(s=s,mode=task,question=example[task],index=j,why=raw["output"]["reason"],
                person=example["name"],noun=example["obj"],trade=example["job"],
                passed=record["ok"],done=record["complete"],n=n,
                overlap=sum(marks),high="".join(map(str,marks)),
                character=raw["name"]["text"],thing=raw["item"]["text"],
                name_ok=record["name_right"],obj_ok=record["object_right"],
                qend=[raw[k]["reason"] for k in ("name","item")],
                trial=trial,seed=seed,source=record["text_hash"],**context(s,example))


def data(root,trials):
    rows={}
    for trial in trials:
        for seed in (1,2,3):
            tag="balladlarge"+str(seed)
            home=root/("v2refrain"+trial+tag)
            checks=root/("v2imprint"+trial+tag)/"positions.json"
            details=json.loads(checks.read_bytes())
            assert details["code"]==code() and details["trial"]==trial and details["seed"]==seed
            if trial!="before":
                assert digest(root/("v2refraindata"+str(seed))/"stream.u16")==details["pack"]
            for task in TITLES:
                meta,_=origin(root,tag,trial,task)
                raw=json.loads((home/("ordinary_"+task+".private")).read_bytes())
                for j,(row,m) in enumerate(zip(meta["rows"],raw,strict=True)):
                    key=f"{trial}_{seed}_{task}_{j}"
                    rows[key]=sample(trial,task,seed,j,meta,row,m,details)
    return dict(cases=SCENES,rows=rows,trials=trials,who=WHO,what=WHAT)


def build(root,trials):
    from imprint_panel import HTML
    assert trials[0]=="before" and len(set(trials))==len(trials)
    raw=json.dumps(data(root,trials),ensure_ascii=True,separators=(",",":"))
    raw=raw.replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
    page=HTML.replace("__PAYLOAD__",raw).encode("utf8")
    folder=root/"private_readings"
    folder.mkdir(exist_ok=True)
    name="mirror" if len(trials)==1 else "mirror_"+"_".join(trials[1:])
    f=folder/(name+".html")
    if f.exists():
        assert f.read_bytes()==page
    else:
        with f.open("xb") as out:
            out.write(page)
    print(name,len(page),sha256(page).hexdigest())


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("trials",nargs="+",choices=TRIALS)
    params=cli.parse_args()
    build(params.root,params.trials)
