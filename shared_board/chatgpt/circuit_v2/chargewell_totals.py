"""CHARGEWELL. Whole edits, stories, gaps and controls. No external truth in the model."""
from collections import defaultdict,Counter
from secondpostr_totals import PANEL,KINDS

BANKS=("delayed","mixed","gru")
ARMS=("native","unit","cap","boost","hold","both")


def tabulate(t,i,bank,items):
    rows={z["j"]:z for z in t["output"]if z["seed"]==i and z["bank"]==bank}
    assert len(rows)==2304 and rows.keys()==items.keys()
    results={}
    for panel in PANEL:
        batch=[x for x in items.values()if x["panel"]==panel]
        assert len(batch)==288
        for which in ARMS:
            counts=Counter()
            groups=defaultdict(list)
            former=defaultdict(list)
            for meta in batch:
                idx=meta["j"]
                z=rows[idx]
                assert 0<=z["mass"]<=1000000 and z["weak"]in (0,1)
                if z["mass"]!=250000:assert int(z["mass"]<250000)==z["weak"]
                role=meta["role"]
                pair=meta["group"],meta["world"]
                for key in KINDS:
                    old,new=meta[key+"_old"],meta[key+"_new"]
                    gold=old if role else new
                    rival=new if role else old
                    choice=z[which+"_"+key]
                    peak=z[which+"_peak_"+key]
                    assert -2<=choice<131 and -2<=peak<131
                    win=int(choice==gold)
                    pre=int(z["native_"+key]==gold)
                    groups[pair].append(win)
                    former[pair].append(pre)
                    counts[key]+=win
                    counts["n"]+=1
                    counts["role"+str(role)]+=win
                    counts["complete"]+=win
                    counts["first"]+=pre
                    counts["lexical"]+=int(peak==gold)
                    counts["broken"]+=int(choice<0)
                    counts["ties"]+=int(choice==-2)
                    counts["fixed"]+=win*(1-pre)
                    counts["spoiled"]+=pre*(1-win)
                    counts["weak"]+=z["weak"]
                    counts["weak_fix"]+=z["weak"]*win*(1-pre)
                    counts["weak_spoil"]+=z["weak"]*pre*(1-win)
                    if old!=new:
                        tag=("stale","false","leak")[role]
                        counts[tag]+=int(choice==rival)
                        counts[tag+"_introduced"]+=int(choice==rival and z["native_"+key]!=rival)
            assert len(groups)==96 and all(len(v)==9 for v in groups.values())and counts["n"]==864
            assert counts["fixed"]-counts["spoiled"]==counts["complete"]-counts["first"]
            prior=sum(all(ys)for ys in former.values())
            whole=sum(all(ys)for ys in groups.values())
            changed=sum(all(ys)and not all(former[k])for k,ys in groups.items())
            stopped=sum(all(ys)and not all(groups[k])for k,ys in former.items())
            assert whole-prior==changed-stopped
            out=dict(seed=i,bank=bank,panel=panel,arm=which,**dict(counts),
                     before=prior,whole=whole,repaired=changed,lost=stopped)
            t["panels"].append(out)
            results[panel,which]=out
    for mode in ARMS[1:]:
        x=results["both",mode]
        shift=x["complete"]-x["first"]
        changed=x["whole"]-x["before"]
        earlier=results["familiar",mode]
        drop=earlier["first"]-earlier["complete"]
        control=x["complete"]-results["both","boost"]["complete"]
        # Also report the more conservative newly introduced counts.
        base=results["both","native"]
        harm=max(x[q]-base[q]for q in ("stale","false","leak"))
        added=max(x[q+"_introduced"]for q in ("stale","false","leak"))
        ok=int(shift>=43 and changed>=5 and drop<=17 and harm<=8)
        t["decision"].append(dict(seed=i,bank=bank,arm=mode,right=x["complete"],gain=shift,
             whole=x["whole"],groups=changed,harm=harm,added=added,loss=drop,constant=control,
             weak=x["weak"],repairs=x["weak_fix"],spoiled=x["weak_spoil"],clear=ok,
             specific=int(ok and added<=8 and control>=17 and mode=="unit")))
