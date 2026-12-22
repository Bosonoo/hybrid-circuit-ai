"""RECTO. Saved-branch test with independent creation of the actual vetoed replies."""
from pathlib import Path
from collections import defaultdict
import argparse
import time
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foreleaf_run as source
from foreleaf_run import read,store,digest,signature,PARENTS,COURSES,DOUBLES,N,c,ending,src,LIMIT
from midstream_cases import exact
from inset_cell import sheets
import recto_cases as t


def folder(h,a,i,k):
    return h/("v2recto"+k+a+str(i))


def design(h,a,i,k,get=read):
    q=source.folder(h,a,i,k)
    assert source.proof(q)==get(q/"restart.json")
    assert source.design(h,a,i,k,get)==get(q/"settings.json")
    files=("recto_cases","recto_run")
    return dict(actor=a,seed=i,course=k,parent=digest(q/"settings.json"),
      result=digest(q/"result.json"),replayed=digest(q/"restart.json"),
      code={name:digest(Path(__file__).with_name(name+".py")) for name in files},
      version=t.lock(),software=str(torch.__version__))


def page_signals(world,v,d,docs,block):
    writer,light,tiles=world
    tasks=c.cases(v)
    readings=defaultdict(dict)
    seen={}
    for origin,pages in t.texts(v,docs[d],tasks).items():
        screen=source.Display(light,tiles,d,[pages,pages])
        printed=[screen.read("own",j) for j in range(N)]
        info=[screen.info["own",j] for j in range(N)]
        seen[origin]=signature(info)
        eye=sheets([writer.pins.encode(x) for x in printed])
        bank=writer.field.deposit(*eye)
        for what in t.ROLES:
            if origin=="own":
                assert info==block[what]["read"]["own"]
            signals=writer.field.read(bank,t.cue(writer,c.prompts(v)[what],N))
            out=writer.field.currents(signals)[0]
            checks=[]
            for j,(b,task) in enumerate(zip(docs[d],tasks,strict=True)):
                who=c.named(v,task,b)
                word=t.goal(what,task,who)
                fact=t.examine(signals,pages[j],printed[j],j,word,who,writer.pins,eye,out)
                what_said=block[what]["answers"]
                checks.append(dict(**fact,light=info[j]["exact"],eligible=int(bool(word)),
                    wrong_name=int(what in ("object","job") and exact(what_said["chosen"][j],who))))
            readings[origin][what]=checks
    return readings,seen


def recompute(z,writer,v,block,what,flags,display):
    before=src.key(z)
    x,stage=writer.proposed(z[1],[c.prompts(v)[what]]*N)
    assert [signature(y.tolist()) for y in x]==[m["proposal"] for m in block[what]["contacts"]]
    calls=[]
    def show(j):
        calls.append(j)
        return display.read("own",j)
    charge=writer.admit(stage,torch.tensor(flags,dtype=torch.bool),show)
    assert calls==[j for j,vote in enumerate(flags) if vote]
    cap=64 if what=="line" else 12
    result,_=source.base.decode_batch(writer,charge,writer.port.mask,None,cap,True)
    assert src.key(z)==before
    return result


def panel(h,a,i,k,v,d,world):
    old=source.folder(h,a,i,k)
    p=ending.original(h,a,i,k)
    r=ending.folder(h,a,i,k)
    trials,block=source.verify(old,p,r,read(old/"settings.json"),v,d)
    docs=read(p/(v+".private"))
    fields,seen=page_signals(world,v,d,docs,block)
    writer,light,tiles=world
    z=ending.read_state(ending.at(r,v,d),block["name"]["initial"])
    pages=t.texts(v,docs[d],c.cases(v))["own"]
    display=source.Display(light,tiles,d,[pages,pages])
    data=[]
    answers={}
    for what in t.ROLES:
        chosen=block[what]["contacts"]
        saved=block[what]["answers"]
        votes=[t.route(x["access"],fields["own"][what][j]["reader_on"],
                  fields["own"][t.swap(what)][j]["reader_on"]) for j,x in enumerate(chosen)]
        flags=[v["veto"] for v in votes]
        result=recompute(z,writer,v,block,what,flags,display)
        answers[what]=signature(result)
        for j,ok in enumerate(flags):
            expected=saved["own" if ok else "direct"][j]
            assert result[j]==expected
            decision=t.score(next(y for y in trials if y["j"]==j and y["target"]==what),votes[j])
            info=dict(panel=v,draw=d,what=what,j=j,inspected=votes[j]["chosen"]*1,
                      alone=decision["own"]["correct"],delivered=decision["chosen"]["correct"],
                      unaided=decision["direct"]["correct"],arms=decision,match=1,
                      reply=signature(expected),origin={m:fields[m][what][j] for m in t.SOURCE})
            data.append(info)
    return dict(panel=v,draw=d,input=digest(source.item(old,v,d)),seen=seen,output=answers,data=data)


def report(blocks,setup):
    assert [(b["panel"],b["draw"]) for b in blocks]==[(v,d) for v in t.SPLIT for d in DOUBLES]
    rows=[r for b in blocks for r in b["data"]]
    totals=t.totals(rows)
    sources=[]
    for source_name in t.SOURCE:
        for what in t.ROLES:
            group=[dict(**{k:v for k,v in r.items() if k!="origin"},
                        **r["origin"][source_name]) for r in rows if r["what"]==what]
            sources.append(dict(source=source_name,what=what,n=len(group),
                 **{key:sum(r[key] for r in group) for key in (*t.EXAM,"light","eligible","folded","first")}))
    return dict(settings=setup,inputs=[signature(b) for b in blocks],
           checks=signature(rows),totals=totals,sources=sources,
           decision=t.decision(totals,sum(r["match"] for r in rows)))


def proof(q,summary):
    return dict(source=digest(q/"result.json"),all=summary["checks"],replay=192)


@torch.inference_mode()
def run(h,a,i,k,restart=False):
    setup=design(h,a,i,k)
    q=folder(h,a,i,k)
    q.mkdir(exist_ok=True)
    path=q/"settings.json"
    if not restart and not path.exists():
        store(path,setup)
    assert read(path)==setup
    if restart:
        assert (q/"result.json").is_file()
    world=source.load(h,a,i,k,read(source.folder(h,a,i,k)/"settings.json"))
    blocks=[]
    for v in t.SPLIT:
        for d in DOUBLES:
            dest=q/(v+str(d)+".json")
            clock=time.monotonic()
            if restart or not dest.exists():
                b=panel(h,a,i,k,v,d,world)
                if not restart:
                    store(dest,b)
                assert b==read(dest)
            blocks.append(read(dest))
            print(a,i,k,v,d,round(time.monotonic()-clock,2),flush=True)
    doc=report(blocks,digest(path))
    if not restart and not (q/"result.json").exists():
        store(q/"result.json",doc)
    assert read(q/"result.json")==doc
    if restart:
        witness=proof(q,doc)
        if not (q/"restart.json").is_file():
            store(q/"restart.json",witness)
        assert read(q/"restart.json")==witness
    print(a,i,k,restart,doc["decision"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("h",type=Path)
    ap.add_argument("a",choices=PARENTS)
    ap.add_argument("i",type=int,choices=(1,2,3))
    ap.add_argument("k",choices=COURSES)
    ap.add_argument("--restart",action="store_true")
    run(**vars(ap.parse_args()))
