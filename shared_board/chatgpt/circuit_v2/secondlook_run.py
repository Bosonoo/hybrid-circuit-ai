"""SECONDLOOK. Fork at the instant before the page can first be seen."""
import argparse
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import haven_run as src
from haven_run import (read,save,digest,MODELS,sig,same,scene,bits,proof,decide,visible,
                       opening,material,config,replay,roll,COUNT,OBJECTS)
from ownvoice_run import codes
from secondlook_measure import (POLICIES,ORIGINS,EVENTS,VIEWS,RESTART,grade,targets,
                               flat,outcomes,totals)


def folder(h,a,i):
    return h/("v2secondlook"+a+str(i))


def setup(h,a,i,deck):
    parent=src.folder(h,a,i)
    assert src.setup(h,a,i,deck)==read(parent/"settings.json")
    assert read(parent/"restart.json")==dict(receipt=digest(parent/"result.json"),
                                             replayed=list(src.RESTART))
    return dict(arm=a,seed=i,n=COUNT,parent=digest(parent/"result.json"),
               settings=digest(parent/"settings.json"),restart=digest(parent/"restart.json"),
               conditions=sig([EVENTS,POLICIES,ORIGINS,VIEWS,RESTART]),engine=str(torch.__version__),
               code={k:digest(Path(__file__).with_name(k+".py")) for k in
                     ("secondlook_measure","secondlook_run","haven_run","haven_cell",
                      "earmark_cell","surpriser_cell","notepad_cell","ownvoice_run")})


def exchange(active,bank,recent):
    """Keep the learned policy's body, previous read, gate, index and probabilities."""
    states=[active[k] for k in POLICIES]
    body=states[-1][:-1]
    assert same(states[0][:-1],body)
    assert all(len(v[-1])==6 and int(v[-1][3].item())==0 for v in states)
    last=states[-1][-1]
    def source(which,l):
        assert which in ORIGINS
        return torch.zeros_like(last[l]) if which=="zero" else active[which][-1][l]
    return body+((source(bank,0),last[1],last[2],last[3],source(recent,4),last[5]),)


def output(w,levels,state,rng,blank):
    row=dict(menu=levels.tolist(),route=decide(levels.tolist()),state=bits(state))
    if blank:
        return row,None
    after,response,end=roll(w,replay(state),rng.clone())
    row.update(future=bits(after),random=proof(end),first=response["first"],
               text=sig(response["text"]),ended=int(response["stopped"]),length=len(response["ids"]))
    return row,response


def mark(result,truth,pieces):
    receipt,response=result
    measured=None if response is None else grade(response["text"],response["stopped"],
                          response["ids"],truth,pieces)
    return dict(reply=receipt,grade=measured)


def trial(variants,atlas,r,phrases,i,j,original):
    w=variants["ordinary"]
    opened,words,h,_,rng=opening(w,atlas,r,i,COUNT+j,"fresh")
    assert opened==original["opened"] and original["question"]==sig(r["check"])
    def see(plain,part,page=False):
        return visible(w.desk,atlas,scene(r,part),plain,page)
    question=see(r["check"],"check")
    if opened["accepted"]:
        shift=r["hero"]+" found the "+OBJECTS[(opened["item"]+1)%len(OBJECTS)]+"."
        pane={k:see(s,"check",True) for k,s in zip(VIEWS,(words,shift,""),strict=True)}
    results={}
    for key in EVENTS:
        base=original["events"][key]
        assert base["visible"]==sig(phrases[key])
        raw=see(phrases[key],"edit")
        states={}
        live=int(opened["accepted"] and base["action"]==2)
        for k in POLICIES:
            menu,s,detail=variants[k].net.pulse(raw,h,False)
            plan=base["plans"][k]
            assert menu.tolist()==base["middle"] and decide(menu.tolist())==base["action"]
            assert bits(s)==plan["state"] and detail==dict(score=plan["score"],hold=plan["hold"])
            states[k]=s
        record=dict(eligible=live)
        results[key]=record
        if not live:
            continue
        active={}
        direct={}
        for k in POLICIES:
            # Preactivation only, just as on the source receipt. It cannot
            # trigger an action here. On Files the actual state must agree.
            menu,t=w.net.scan(question,states[k],False)
            active[k]=t
            direct[k]=output(w,menu,t,rng,False)
            assert direct[k][0]==base["plans"][k]["reply"]
            if direct[k][0]["route"]==3:
                fresh,u=variants[k].net.scan(question,states[k],False)
                assert torch.equal(fresh,menu) and same(t,u)
        entries={}
        cache={}
        for b in ORIGINS:
            entries[b]={}
            for u in ORIGINS:
                probe=exchange(active,b,u)
                match=bits(probe)
                if match not in cache:
                    views={}
                    for v,light in pane.items():
                        menu,t=w.net.scan(light,probe,True)
                        views[v]=output(w,menu,t,rng,v=="blank")
                    cache[match]=(probe,views)
                exact,views=cache[match]
                assert same(probe,exact)
                if b==u and b in POLICIES:
                    for v,light in pane.items():
                        ref=base["plans"][b]["views"][v]
                        assert ref==views[v][0]
                        menu,t=variants[b].net.scan(light,active[b],True)
                        assert menu.tolist()==ref["menu"] and bits(t)==ref["state"]
                        if not same(active[b],probe):
                            lev,c=w.net.scan(light,probe,True)
                            assert same(c,t) and torch.equal(lev,menu)
                entries[b][u]=views
                assert bits(probe)==match
        # Only the examiner below receives expected words. No asked-for
        # prefix, route or stopping cue has reached the writer.
        truth=targets(r,key,opened["item"])
        pieces=[*w.port.encode(codes(truth["goal"])),3]
        record["forecasts"]={k:mark(x,truth,pieces) for k,x in direct.items()}
        record["views"]={b:{u:{v:mark(x,truth,pieces) for v,x in views.items()}
                               for u,views in d.items()} for b,d in entries.items()}
        record["bank_equal"]=int(torch.equal(*(active[k][-1][0] for k in POLICIES)))
        record["recent_equal"]=int(torch.equal(*(active[k][-1][4] for k in POLICIES)))
        record["distinct"]=len(cache)
        assert all(bits(active[k])==direct[k][0]["state"] for k in POLICIES)
    assert bits(h)==opened["live"] and proof(rng)==opened["position"]
    return results


def measure(z,src,j):
    rows=flat(z,src,j)
    fore,swaps=outcomes(z,src,rows,j)
    return rows,fore,swaps


@torch.inference_mode()
def run(h,a,i,restart=False):
    deck=material(h)
    parent=src.folder(h,a,i)
    receipt=read(parent/"result.json")
    cfg=setup(h,a,i,deck)
    out=folder(h,a,i)
    if not restart:
        out.mkdir(exist_ok=True)
        save(out/"settings.json",cfg)
    assert read(out/"settings.json")==cfg
    models,atlas=src.writers(h,a,i,config(i,deck[-1]))
    hashes=[]
    records=[]
    crosses=[]
    for j,r in enumerate(deck[2]):
        name="case%02d.json"%j
        base=read(parent/name)
        key=digest(parent/name)
        assert base["index"]==j and key==receipt["proof"][j]
        assert base["setup"]==sig(read(parent/"settings.json"))
        path=out/name
        if not restart and not path.exists():
            start=time.monotonic()
            evidence=trial(models,atlas,r,deck[3][j],i,j,base["record"])
            save(path,dict(index=j,parent=key,config=sig(cfg),record=evidence,
                            seconds=time.monotonic()-start))
        x=read(path)
        assert x["config"]==sig(cfg) and x["index"]==j and x["parent"]==key
        if restart and j in RESTART:
            assert trial(models,atlas,r,deck[3][j],i,j,base["record"])==x["record"]
        rows,pairs,crossed=measure(x["record"],base["record"],j)
        hashes.append(digest(path))
        records.extend(pairs)
        crosses.extend(crossed)
        if not j or (j+1)%4==0:
            print(a,i,j+1,len(rows),len(crosses),flush=True)
    summary=totals(records,crosses)
    result=dict(setup=sig(cfg),proof=hashes,records=sig(records),crosses=sig(crosses),summary=summary)
    if not restart:
        save(out/"result.json",result)
    assert result==read(out/"result.json")
    if restart:
        save(out/"restart.json",dict(proof=digest(out/"result.json"),repeated=list(RESTART)))
    print(a,i,[v for v in summary["natural"] if v["event"]=="aside"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=MODELS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
