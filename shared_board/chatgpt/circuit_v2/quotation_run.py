"""QUOTATION. Reconstruct fixed self-written GIFTBOX histories and grade independent returns."""
from pathlib import Path
import argparse
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import giftbox_cases as g
import giftbox_run as old
import quotation_cell as cell
import quotation_grade as judge
from giftbox_run import store,read,private,digest,fingerprint,N

FILES=("quotation_cell","quotation_grade","quotation_run","giftbox_run","giftbox_grade","giftbox_cases",
       "marginalia_cell","marginaliar_release","marginalia_run","inset_body","inset_cell","refrain_run")


def folder(h,a,i,k):
    return h/("v2quotation"+k+a+str(i))


def settings(h,a,i,k):
    p=old.folder(h,a,i,k)
    config=old.metadata(h,a,i,k)
    assert {u:v for u,v in read(p/"settings.json").items() if not u.startswith("extra_")}==config
    return dict(actor=a,seed=i,course=k,config=digest(p/"settings.json"),weights=config["model"],
       course_hash=config["lesson"],policy=config["controller"],limit=cell.LIMIT,
       version=str(torch.__version__),copies=judge.REPEATS,draw=judge.SEED,
       code={s:digest(Path(__file__).with_name(s+".py")) for s in FILES})


def probe(writer,weights,screen,d,state,question):
    untouched=fingerprint(state)
    x,stage=writer.proposed(state,[question]*N)
    before=fingerprint(stage[1])
    calls=[]
    def observe(j):
        calls.append(j)
        return screen.view(d,j)
    v,inlet=writer.choose(stage,x,weights,observe)
    readit=v>0.
    assert calls==torch.nonzero(readit).flatten().tolist()
    revised,features=cell.apply(writer,stage,inlet)
    assert (revised[1][-1][0] is inlet[1][-1][0]) and (revised[1][-1][1] is inlet[1][-1][1])
    zero=torch.zeros(g.CAP,N)
    typed,last=old.decode_batch(writer,revised,writer.port.mask,zero,g.CAP,True)
    first,out=old.decode_batch(writer,inlet,writer.port.mask,zero,g.CAP,True)
    assert untouched==fingerprint(state) and before==fingerprint(stage[1])
    return dict(**features,state=untouched,prepared=before,volts=v.tolist(),calls=calls,
         signals=x.tolist(),after=fingerprint(last),original=fingerprint(out),
         checks=readit.int().tolist(),said=typed,prior=first,question=g.signature(question))


def confirm(x,prior):
    for k in ("state","prepared","volts","calls","signals","checks","question"):
        assert x[k]==prior[k],k
    assert x["original"]==prior["returned"]["chosen"]
    assert x["prior"]==prior["answers"]["chosen"]
    for j,b in enumerate(x["copy"]):
        assert 0<=b<=x["active"][j]<=x["checks"][j]<=1
        assert x["said"][j]==prior["answers"]["own" if b else "direct"][j]


def go(root,mode,prior,w,weight,light,tiles,i,restart):
    starts={}
    original={}
    for d in g.DRAWS:
        values,s=old.opening(w,i,d,mode)
        s=old.keep(root/(mode+"start"+str(d)+".pt"),s,True)
        pause,starts[d]=old.msg(w,s,g.PAUSE)
        original[str(d)]=dict(opening=values,initial=fingerprint(s),pause=pause,
                            interrupted=fingerprint(starts[d]))
    assert prior["inputs"]==original
    screen=old.page.Screen(light,tiles,original)
    results={}
    for d in g.DRAWS:
        for sw,r in g.HISTORIES:
            if restart and d!=sw:
                continue
            key=old.name(d,sw,r)
            answer,s=old.msg(w,starts[d],g.change(sw,r))
            if d==sw:
                s=old.keep(root/(mode+key+".pt"),s,True)
            assert prior["worlds"][key]==dict(d=d,switch=sw,route=r,reply=answer,proof=fingerprint(s))
            for t,words in enumerate(g.QUERIES):
                for q,text in enumerate(words):
                    if restart and (d,r,t,q) not in g.CHECK:
                        continue
                    index=old.point(key,t,q)
                    reply=probe(w,weight,screen,d,s,text)
                    confirm(reply,prior["actions"][index])
                    results[index]=reply
            print(mode,key,len(results),flush=True)
    assert len(results)==(4 if restart else 48)
    earlier={(v["draw"],v["j"]):v for v in prior["screens"]}
    assert all(earlier[k]==r for k,r in screen.trace.items())
    return results


def verified(p,root,mode,get=read):
    proof=get(p/(mode+".json"))
    assert digest(p/"settings.json")==proof["settings"]
    assert digest(root/(mode+".json"))==proof["prior"]
    assert digest(root/(mode+"_restart.json"))==proof["replay"]
    source,records,gate=old.verified(root,mode,get)
    assert get(root/(mode+"_restart.json"))==old.again_receipt(root,mode,source)
    f=p/(mode+".private")
    assert digest(f)==proof["results"]
    doc=read(f)
    assert set(doc)==set(source["actions"])
    for key,x in doc.items():
        confirm(x,source["actions"][key])
    table,score=judge.summarize(doc,records,mode)
    assert g.signature(table)==proof["tables"] and score==proof["score"]
    return doc,table,proof


def receipt(p,mode,doc):
    tags=[old.point(old.name(d,d,r),t,q) for d,r,t,q in g.CHECK]
    return dict(source=digest(p/(mode+".json")),proof=g.signature({j:doc[j] for j in tags}),trials=N*len(tags))


@torch.inference_mode()
def run(h,a,i,k,phase):
    start=time.monotonic()
    mode=phase.split("_")[0]
    restart=phase.endswith("_restart")
    p=folder(h,a,i,k)
    cfg=settings(h,a,i,k)
    old.setting(p,cfg)
    root=old.folder(h,a,i,k)
    source,records,gate=old.verified(root,mode)
    assert read(root/(mode+"_restart.json"))==old.again_receipt(root,mode,source)
    w,weights,light,tiles,_=old.actor(h,a,i,k,old.metadata(h,a,i,k))
    f=p/(mode+".json")
    if restart or not f.is_file():
        doc=go(root,mode,source,w,weights,light,tiles,i,restart)
        if restart:
            actual,_,_=verified(p,root,mode)
            assert all(x==actual[j] for j,x in doc.items())
            marker=receipt(p,mode,actual)
            out=p/(phase+".json")
            if not out.exists():
                store(out,marker)
            assert read(out)==marker
        else:
            table,score=judge.summarize(doc,records,mode)
            out=p/(mode+".private")
            private(out,doc)
            store(f,dict(settings=digest(p/"settings.json"),prior=digest(root/(mode+".json")),
             replay=digest(root/(mode+"_restart.json")),results=digest(out),
             tables=g.signature(table),score=score,seconds=time.monotonic()-start))
    _,_,r=verified(p,root,mode)
    print(a,i,k,phase,r["score"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("h",type=Path)
    parser.add_argument("a",choices=g.PARENTS)
    parser.add_argument("i",type=int,choices=(1,2,3))
    parser.add_argument("k",choices=g.COURSES)
    parser.add_argument("phase",choices=old.PHASES)
    run(**vars(parser.parse_args()))
