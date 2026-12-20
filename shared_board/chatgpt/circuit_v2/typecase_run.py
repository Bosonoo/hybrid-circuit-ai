"""Free spelling and independent notebook rollouts. No intervention is a policy input."""
from pathlib import Path
import argparse
import json
import sys
import time
from hashlib import sha256
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from typecase_train import directory,origins,ARMS,VIEWS,STEPS
from typecase_cell import Typecase,letters
from typecase_cases import verify,fresh,summarize
from jot_cases import stamp
from jotlex_cases import exams,trace,signature as traceproof,result,collapse
from jotlex_run import individual,judge
from jotr_run import actor_for,CODE
from jotr_tune import readpack,compare
from jot_run import trial
from book_train import assign,digest,setup,signature,store
from keyway_world import atlas
from waymark_run import retain,dump


TESTS=("parent","raw","aligned","crossed")
SOURCES="typecase_run typecase_cell typecase_cases typecase_train jotlex_cases jotlex_run "+' '.join(CODE)


def writer(root,arm,i,test):
    setup("cpu",i)
    a,r=actor_for(root,arm,i,True)
    folder=directory(root,arm,i)
    cfg=json.loads((folder/"settings.json").read_bytes())
    record=json.loads((folder/"result.json").read_bytes())
    assert cfg["origin"]==a.proof["speech"] and cfg["bank"]==a.proof["net"]
    assert cfg["source"]==origins() and record["config"]==signature(cfg)
    assert record["proof"]["exact"] and len(record["curves"])==STEPS
    assert cfg["cases"]==verify() and cfg["seed"]==i and cfg["arm"]==arm
    assert test in TESTS
    code=""
    if test!="parent":
        variant="aligned" if test=="crossed" else test
        rule=letters(r.codec,variant=="aligned")
        assert signature(rule)==cfg["paths"][variant]
        net=Typecase(a.net,rule,"crossed" if test=="crossed" else "normal")
        source=folder/(variant+".f32")
        code=digest(source)
        assert code==record["sha256"][variant]
        assign(source,net.head)
        assert code==compare(net.head)
        r.net=a.net=net.eval().requires_grad_(False)
    whole=compare(a.net)
    a.proof.update(speech=whole,joint=sha256((a.proof["net"]+whole).encode()).hexdigest())
    return a,r,dict(run=arm+str(i),seed=i,group=arm,form=test,projection=code,
                    origin=cfg["origin"],config=record["config"],test=stamp(),cases=cfg["cases"],
                    after=True,**a.proof,code=origins(SOURCES))


def start(root,arm,i,test):
    actor,reader,settings=writer(root,arm,i,test)
    bank,proof=atlas(root)
    settings.update(bank=proof)
    folder=root/("v2typecaseexam"+test+arm+str(i))
    folder.mkdir(exist_ok=True)
    path=folder/"settings.json"
    if path.exists():
        assert json.loads(path.read_bytes())==settings
    else:
        store(path,settings)
    return folder,actor,reader,bank


def score_questions(actor,reader,rows,original):
    buf=[]
    past={}
    for offset in range(0,len(rows),40):
        batch=rows[offset:offset+40]
        turns=judge(actor,reader,batch)
        buf.extend(turns)
        if offset%160==0:
            k=(offset//160*7)%len(turns)
            individual(actor,batch[k],turns[k])
        for row,d in zip(batch,turns,strict=True):
            key=(row["q"],row["page"])
            answer=(d["reply"],d["open"],d["back"],d["stop"])
            assert past.setdefault(key,answer)==answer
    assert len(past)==(950 if original else 520)
    return buf


def review(root,actor,reader,i,folder):
    data,cfg=readpack(root,i)
    exposures=trace(data.numpy(),reader.tokens)
    group=list(exams())
    new=list(fresh())
    first=score_questions(actor,reader,group,True)
    second=score_questions(actor,reader,new,False)
    raw=json.dumps([first,second],allow_nan=False,separators=(",",":")).encode()
    dump(folder/"answers.private",raw)
    rows=[result(q,exposures,reader.tokens,d) for q,d in zip(group,first,strict=True)]
    main,cells=collapse(rows)
    print("original route, familiar, real, invented",*[main[k] for k in
          ("route","familiar_object","withheld_object","invented_object")],flush=True)
    unseen=summarize(new,second)
    print("new",unseen,flush=True)
    return dict(weights=actor.proof["speech"],data=cfg["sha256"],trace=traceproof(exposures),
                source=sha256(raw).hexdigest(),main=main,cells=cells,unseen=unseen)


@torch.inference_mode()
def run(root,arm,seed,job):
    for test in (TESTS if job=="lex" else VIEWS):
        print(arm,seed,job,test,flush=True)
        folder,actor,reader,bank=start(root,arm,seed,test)
        checks=dict(lex=lambda:review(root,actor,reader,seed,folder),
                    desk=lambda:trial(actor,bank,folder),
                    old=lambda:retain(root,folder,actor,reader,arm+str(seed)))
        path=folder/(job+".json")
        pin=digest(folder/"settings.json")
        if path.exists():
            assert json.loads(path.read_bytes())["settings"]==pin
            continue
        t0=time.monotonic()
        row=checks[job]()
        row.update(seconds=time.monotonic()-t0,settings=pin)
        store(path,row)
        print("elapsed",round(row["seconds"],2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("job",choices=("lex","desk","old"))
    a=p.parse_args()
    run(a.root,a.arm,a.seed,a.job)
