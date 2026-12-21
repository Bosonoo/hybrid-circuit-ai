"""CURTAIN. Frozen continuous question answering with reduced visual update fractions."""
import argparse
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from curtain_cell import GAINS,see
from backwash_run import (read,config as parent,prepared,recover,load,atlas,pages,stimulus,digest,
                        fingerprint,EVENTS,BODY,PHASES,noises,private,store)
from foldback_run import respond,assess,compare

PAPER=("own","other")


def config(q,source,z):
    x=parent(q,source,z)
    x["code"].update({k:digest(Path(__file__).with_name(k+".py"))
                        for k in ("curtain_run","curtain_cell","book_cell","book_scan","book_residual")})
    return dict(**x,gains=GAINS,primary="small",views=list(PAPER))


def grade(ref,words,reference):
    """Counts based on every recorded response. Both sides in a pair have to succeed."""
    outcomes=[]
    by_gain={}
    changed=[]
    for kind in GAINS:
        live=[]
        for h in EVENTS:
            for method in PAPER:
                key="_".join((kind,h,method))
                current=assess(ref,words[key],method,h)
                outcomes.extend(dict(gain=kind,**r) for r in current)
                live.extend(current)
        panel=live+[r for r in reference if r["source"] not in PAPER]
        by_gain[kind]=compare(panel)
    assert by_gain["ordinary"]==compare(reference)
    rows={(x["gain"],x["history"],x["source"],x["j"]):x for x in outcomes}
    direct={(x["history"],x["j"]):x for x in reference if x["source"]=="direct"}
    for (gain,h,method,j),row in rows.items():
        base=direct[h,j]
        old=rows["ordinary",h,method,j]
        y=dict(gain=gain,history=h,source=method,j=j)
        for label in ("update","requested","opening_on_page","name_on_page"):
            correct=row[label]
            orig=old[label]
            # The paper answers use the actual presented word as the target.
            # A direct answer can happen to match either displayed page.
            k=label
            if label=="opening_on_page":
                k="opening_a" if method=="own" else "opening_b"
            if label=="name_on_page":
                on=bool(row["unambiguous"])
                k="visible_a" if row["printed_a"] else "visible_b"
            else:
                on=True
            prior=base[k]*int(on)
            y[label+"_loss"]=prior*(1-orig)
            y[label+"_restore"]=prior*(1-orig)*correct
            y[label+"_gain"]=correct*(1-prior)
            y[label+"_hurt"]=(1-correct)*prior
            y[label+"_damage"]=(1-correct)*orig
            y[label+"_fix"]=correct*(1-orig)
        changed.append(y)
    def total(key,k,source=None,h=None):
        return sum(x[k] for x in changed if x["gain"]==key and
                   (source is None or x["source"]==source) and (h is None or x["history"]==h))
    verdict=[]
    for key,rec in by_gain.items():
        def least(field):
            return min(sum(x[field] for x in rec["pairs"] if x["history"]==h) for h in EVENTS)
        def transfer(field):
            return min(total(key,field+"_gain","own",h)-total(key,field+"_hurt","own",h) for h in EVENTS)
        count=total(key,"update_loss")
        back=total(key,"update_restore")
        misses=total(key,"update_hurt","own")+total(key,"requested_hurt","own")
        first=least("follow_first")
        names=least("follow_name")
        gain=transfer("opening_on_page")
        named=transfer("name_on_page")
        preserve=int(count>=4 and 4*back>=3*count and not misses)
        useful=int((first>=3 and gain>=3) or (names>=2 and named>=3))
        verdict.append(dict(gain=key,both_losses=count,both_recovered=back,own_misses=misses,
                            harm_vs_ordinary=total(key,"update_damage")+total(key,"requested_damage"),
                            own_real_losses=total(key,"update_loss","own","change"),
                            own_real_back=total(key,"update_restore","own","change"),
                            first_pairs=first,name_pairs=names,first_gain=gain,name_gain=named,
                            powered=int(count>=4),protected=preserve,reading=useful,passed=preserve*useful))
    pairs=[dict(gain=k,**x) for k,r in by_gain.items() for x in r["pairs"]]
    return dict(rows=outcomes,differences=changed,verdict=verdict,pairs=pairs)


@torch.inference_mode()
def run(root,arm,i,phase):
    start=time.monotonic()
    suffix=phase+arm+str(i)
    q=root/("v2foldback"+suffix)
    doc=read(q/"result.json")
    old=read(q/"settings.json")
    cfg=config(q,old,doc)
    p=root/("v2curtain"+suffix)
    p.mkdir(exist_ok=True)
    settings=p/"settings.json"
    if not settings.exists():
        store(settings,cfg)
    assert read(settings)==cfg
    finished=p/"result.json"
    if finished.exists():
        assert read(finished)["config"]==digest(settings) and read(finished)["words"]==digest(p/"answers.private")
        return
    reader,port,info=prepared(root,arm,i,phase)
    lens,record=load(root/"v2keywaylens","lines")
    bank,stamp=atlas(root)
    original,receipt=recover(root,arm,i,phase,info,record["weights"],stamp)
    assert receipt==old
    base=read(q/"replies.private")
    states=torch.load(q/"paused.pt",map_location="cpu",weights_only=True)
    rng=noises(i)
    taps=[]
    words={}
    proof={}
    for how in PAPER:
        cues,checks=stimulus(lens["light"],bank,port,pages(original,how))
        assert checks==[{k:v for k,v in x.items() if k!="source"} for x in doc["lights"]
                         if x["source"]==how]
        for h in EVENTS:
            ref=h+"_"+how
            s=states[h]
            assert fingerprint(s)==doc["states"][h+"_direct"][0]
            for mode,g in GAINS.items():
                key=mode+"_"+ref
                before,layer=see(reader,cues,s,g,mode=="ordinary" and how=="own")
                for data in layer:
                    taps.append(dict(history=h,**data))
                y,hashes=respond(reader,port,rng,before,None)
                if mode=="ordinary":
                    assert hashes==doc["states"][ref] and y==base[ref]
                words[key]=y
                proof[key]=hashes
                assert fingerprint(s)==doc["states"][h+"_direct"][0]
            print(arm,phase,i,ref,"replicated",flush=True)
    outcome=grade(original,words,doc["rows"])
    private(p/"answers.private",words)
    store(finished,dict(config=digest(settings),words=digest(p/"answers.private"),after=proof,
                        time=time.monotonic()-start,layers=taps,**outcome))
    print(outcome["verdict"][2],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=BODY)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("phase",choices=PHASES)
    run(**vars(cli.parse_args()))
