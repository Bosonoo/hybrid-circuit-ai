"""LASTLETTERR. Check original probes, full answers and evidence-specific harms."""
import sys
from pathlib import Path
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lastletterr_cell as cell
from lastletterr_cell import prior,body,language,lesson,control

PIVOT=("same","shared")
PRIMARY=("third_missing","tail_missing")


def panels(deck):
    if deck=="family":
        return (*prior.PROBES,*cell.MORE)
    return prior.PROBES if deck in ("same","new","shared","warm") else ("clean",)


def comparison(rows,s,c,net,head,w,base,probe):
    active=cell.intervene(s,rows,probe)
    p,v=language(net,rows,active)
    evidence=c.repeat_interleave(5,0)
    rules,signal=cell.choose(p,v,evidence,w,base)
    # Exchange only the four provenance values, preserving every other
    # component, question, answer drive and visible page.
    swapped=c[torch.arange(len(rows))^1].repeat_interleave(5,0)
    rules["other"]=cell.choose(p,v,swapped,w,base)[0]["origin"]
    rules["lost"]=cell.choose(p,v,torch.zeros_like(evidence),w,base)[0]["origin"]
    assert set(rules)==set(cell.RULES)
    route,direct,page,_,gold,_=lesson.valid_options(net,head,rows,p,v)
    alt=lesson.eyes(net,head,rows,"twin")
    rival=gold.astype(object)
    rival[3::5]=np.array([r.alternative for r in rows])
    info={}
    counts={}
    for rule in cell.RULES:
        info[rule],counts[rule]=prior.measure(rules[rule],route,direct,page,alt==rival)
    return info,counts,signal.view(-1,5),direct.reshape(-1,5),page.reshape(-1,5)


def study(out,name,net,head,w,base,reference,reverse):
    rows=cell.deck(name)
    s,c=cell.experience(net,rows,aside=name=="aside")
    old=prior.state(net,rows)
    if name!="aside":
        assert torch.equal(old.values,s.values) and torch.equal(old.volts,s.volts)
    for probe in panels(name)[::-1] if reverse else panels(name):
        results,summary,signal,direct,page=comparison(rows,s,c,net,head,w,base,probe)
        for key,item in summary.items():
            original=results["first"]
            now=results[key]
            gained=now["hit"]&~original["hit"]
            lost=original["hit"]&~now["hit"]
            extra=now["calls"][1::2,1]&~original["calls"][1::2,1]
            data=dict(panel=name,probe=probe,rule=key,**item,
                    late_repairs=int(gained[:,0].sum()),original_losses=int(lost[:,0].sum()),
                    update_losses=int(lost[1::2,1].sum()),extra_stale=int(extra.sum()),
                    distinct=int((now["calls"]!=original["calls"]).sum()))
            if name!="family" and key in ("first","weakest","never","always"):
                assert data==reference[name,probe,key]
            before=original["hit"].all(1)
            after=now["hit"].all(1)
            a=before[::2]&before[1::2]
            b=after[::2]&after[1::2]
            out["totals"].append(dict(**data,spoiled_pairs=int((a&~b).sum()),
                              added_pairs=int((~a&b).sum())))
        for j in range(len(rows)):
            def pack(y):
                return sum(int(a)<<k for k,a in enumerate(y))
            bits={m+"_"+tag:pack(results[m][tag][j]) for tag in ("hit","calls","other")
                  for m in ("first","weakest","origin","blind","other","lost")}
            out["evidence"].append(dict(panel=name,probe=probe,j=j,
                  source=float(signal[j,0]),current=float(signal[j,1]),suggested=float(signal[j,2]),
                  direct=pack(direct[j]),page=pack(page[j]),**bits))


def verdict(rows):
    t={(v["panel"],v["probe"],v["rule"]):v for v in rows}
    def item(p,q="clean",rule="origin"):
        return t[p,q,rule]
    core=[(p,q) for p in PIVOT for q in PRIMARY]
    def delta(k):
        return min(item(p,q)[k]-item(p,q,"first")[k] for p,q in core)
    repaired=delta("original")
    looked=delta("origin_go")
    risk=max(max(item(p,q)[c] for c in ("update_losses","extra_stale")) for p,q in core)
    clean=max(item(p)["spoiled_pairs"] for p in cell.VENUES)
    fresh=min(item("family",q)["original"] for q in cell.MORE)
    changed=max(item("family",q)["stale"] for q in cell.MORE)
    weak=max(item(p,"quarter")["update_losses"] for p in (*PIVOT,"family","warm","new"))
    ok=item("family")["pairs"]
    def excess(mode):
        return sum(item(p,q,mode)["stale"]-item(p,q)["stale"] for p,q in core)
    spare=excess("blind")
    other=excess("other")
    loss=max(item(p,q,"blind")["original"]-item(p,q)["original"] for p,q in core)
    narrow=int(min(repaired,looked)>=160 and max(risk,clean)<=4 and fresh>=200
             and changed<=4 and weak<=4 and ok>=96)
    useful=int(narrow and spare>=16*len(core) and other>=16*len(core) and loss<=4)
    wins=sum(item(p)["original"]-item(p,rule="first")["original"]>=8
           and item(p)["value10"]>item(p,rule="first")["value10"] for p in prior.TRANSFER)
    return dict(repairs=repaired,looks=looked,risk=risk,clean_loss=clean,new_hits=fresh,
          stale=changed,quarter=weak,clean=ok,blind_difference=spare,
          exchanged_difference=other,comparisons=len(core),original_loss=loss,
          transfer=wins,narrow=narrow,source_effect=useful,broad=int(useful and wins>=2))
