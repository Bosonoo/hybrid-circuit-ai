"""SURPRISER. Recount complete, partial and replayed evidence separately."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from surprise_scores import score,counts,grade,DECODERS,VARIANTS
from surpriser_run import (MODELS,identity,CHECK,PANELS,ORIGINAL,sig,digest,read,
                           folder,settings,cases,SAVE_AT)
from surpriser_cell import ARMS
from surpriser_cases import STEPS
ROOT=report.DATA


def observed(p):
    return report.read(p.relative_to(ROOT))


def record(root,meta,mode,table,cfg):
    dest=root/mode
    if not (dest/"result.json").exists():
        return None
    result=observed(dest/"result.json")
    data=observed(dest/"training.json")
    assert result["history"]==digest(dest/"training.json")
    assert result["parameters"]==digest(dest/"parameters.f32")
    assert result["state"]==digest(dest/"restart100.pt")
    assert result["settings"]==sig([cfg,mode])
    assert result["steps"]==len(data)==STEPS and result["replayed"]==10
    assert sig([r["wait"] for r in data])==result["wait"]
    assert sig(data[100:110])==result["proof"]
    assert data[-1]["weights"]==result["parameters"]
    p=root/"practice.json"
    assert result["course"]==digest(p)
    audit=observed(p)
    assert sig(audit["lock"])==cfg["course"]
    assert audit["initial"]["error"]<cfg["tolerance"]
    table["training"].append(dict(**meta,condition=mode,**result,
        error=audit["initial"]["error"],checked=audit["initial"]["checked"],
        signals=sum(audit["activity"][k]!="" for k in audit["activity"])))
    for j,line in enumerate(data,1):
        assert line["step"]==j
        if j in (1,2,100,110,STEPS) or j%128==0:
            table["steps"].append(dict(**meta,condition=mode,step=j,total=line["total"],
                    language=line["parts"][0],preserve=line["parts"][1],
                    menu=line["parts"][2],drift=line["parts"][3],
                    wait_norm=line["norms"][0],spell_norm=line["norms"][1],
                    initial=line["detail"].get("initial.weight",""),
                    bend=line["detail"].get("bend.weight",""),
                    lift=line["detail"].get("lift.weight",""),
                    pause=line["detail"].get("pause.weight",""),
                    model=line["weights"],permission=line["wait"]))
    return result


def inspect(r,p,j,key,mode):
    loc=p/mode/("case%02d.json"%j)
    private=loc.with_suffix(".private")
    row=observed(loc)
    assert row["j"]==j and row["case"]==sig(r) and row["setup"]==key and row["model"]==mode
    assert row["outputs"]==digest(private)
    source=read(private)
    seen=set()
    result={}
    for view in VARIANTS:
        data=row["visits"][view]
        v=score(r,view,data)
        for k in DECODERS:
            wrong=0
            if view!="cancel" and data["initial"]>=0:
                label=view+"_"+k
                seen.add(label)
                answer=source[label]
                x=data[k]
                assert 1<=x["used"]<=12 and (x["ended"] or x["used"]==12)
                assert x==dict(used=x["used"],**grade(r["hero"],answer,x["ended"]))
                wrong=int(answer.endswith("ll.") and not answer.endswith(" bell."))
            v[k+"_fragment"]=wrong
            v[k+"_fragment_write"]=v["can_write"]*wrong
            v[k+"_item"]=data.get(k,{}).get("item",-1)
        result[view]=v
    assert seen==set(source)
    return result,digest(loc),row["visits"]


def totals(block):
    a=counts(block)
    extra={}
    for suffix in ("","_write"):
        extra["bad_tail"+suffix]=sum(v[k+"_fragment"+suffix] for v in block for k in DECODERS[1:])
    formed={v[k+"_item"] for v in block for k in DECODERS[1:] if v[k]}
    return dict(**a,**extra,valid_draws=a["sample0"]+a["sample1"],kinds=len(formed))


def outcome(block,loss):
    op,n,c=(block[k] for k in VARIANTS)
    size=op["n"]
    assert size in (8,16) and n["n"]==c["n"]==size
    ok=int(op["greedy"]>=.75*size and n["greedy"]>=.75*size and
          op["recognised"]>=3 and op["distinct"]>=size//2 and
          c["wait"]==c["observed"]==size and loss<=1 and
          (size>8 or op["valid_draws"]>=12))
    return dict(n=size,greedy=op["greedy"],specific=n["greedy"],items=op["recognised"],
          diverse=op["distinct"],valid=op["valid_draws"],sample_items=op["kinds"],
          fragments=op["bad_tail"],issued=op["bad_tail_write"],wait=c["wait"],write=c["write"],
          old_loss=loss,passed=ok)


def count_changes(left,right,keys):
    n=sum(a[k] and not b[k] for a,b in zip(left,right,strict=True) for k in keys)
    m=sum(b[k] and not a[k] for a,b in zip(left,right,strict=True) for k in keys)
    return n,m


def decisions(meta,t,boards,complete):
    finals={}
    for panel in PANELS:
        tag=dict(**meta,panel=panel,replayed=complete)
        outputs={}
        parent=boards[panel,"parent","named"]
        for k in CHECK:
            block={}
            for condition in VARIANTS:
                raw=boards[panel,k,condition]
                v=totals(raw)
                block[condition]=v
                t["totals"].append(dict(**tag,model=k,view=condition,**v))
            loss=count_changes(parent,boards[panel,k,"named"],["greedy"])[0]
            values=outcome(block,loss)
            t["proposals"].append(dict(**tag,model=k,**values))
            outputs[k]=values
        current=outputs["held"]
        gain=current["valid"]-outputs["reset"]["valid"]
        fewer=outputs["reset"]["fragments"]-current["fragments"]
        finals[panel]=int(current["passed"] and
                         (panel!="fresh" or (gain>=2 and fewer>=1)))
        for baseline in ("reset","ablated","parent"):
            old=boards[panel,baseline,"open"]
            new=boards[panel,"held","open"]
            losses,repairs=count_changes(old,new,DECODERS[1:])
            assert repairs-losses==current["valid"]-outputs[baseline]["valid"]
            t["comparison"].append(dict(**tag,against=baseline,repaired=repairs,spoiled=losses,
                 net=repairs-losses,tail_reduction=outputs[baseline]["fragments"]-current["fragments"],
                 menu_tail_reduction=outputs[baseline]["issued"]-current["issued"]))
    t["decisions"].append(dict(**meta,**finals,replayed=complete,
                             passed=int(complete and all(finals.values()))))


def one(a,i,rows,table):
    root=folder(ROOT,a,i)
    if not (root/"settings.json").exists():
        return
    meta=dict(arm=a,seed=i)
    cfg=observed(root/"settings.json")
    assert cfg==settings(ROOT,a,i)
    table["settings"].append(dict(**{k:x for k,x in cfg.items() if k!="code"},**cfg["code"]))
    logs={k:record(root,meta,k,table,cfg) for k in ARMS}
    if not (root/"result.json").exists():
        return
    if not all(logs.values()):
        return
    assert len({v["wait"] for v in logs.values()})==1
    assert observed(root/"result.json")=={k:sig(x) for k,x in logs.items()}
    p=root/"proposals"
    if not (p/"settings.json").exists():
        return
    mode=observed(p/"settings.json")
    assert mode==identity(ROOT,a,i)
    key=sig(mode)
    refs={}
    checks=0
    sets=defaultdict(list)
    for j,r in enumerate(rows):
        panel,=[k for k,(lo,hi) in PANELS.items() if lo<=j<hi]
        all_views={}
        for who in CHECK:
            if not (p/who/("case%02d.json"%j)).exists():
                return
            got,receipt,seen=inspect(r,p,j,key,who)
            refs[who+str(j)]=receipt
            all_views[who]=seen
            for view,v in got.items():
                sets[panel,who,view].append(v)
                table["items"].append(dict(**meta,panel=panel,trial=j,form=r["form"],model=who,
                   view=view,**v,receipt=receipt))
        for v in VARIANTS:
            assert len({str(all_views[k][v]["menu"]) for k in CHECK[1:]})==1
            assert len({all_views[k][v]["image"] for k in CHECK})==1
        m=p/("cut%02d.json"%j)
        if not m.is_file():
            return
        x=observed(m)
        assert x["case"]==j and x["state"]==digest(m.with_suffix(".pt"))
        assert 0<x["prefix"]<=SAVE_AT and x["additional"]<=12-SAVE_AT
        refs["restore"+str(j)]=digest(m)
        checks+=x["additional"]
        table["cuts"].append(dict(**meta,panel=panel,**x))
    if not (p/"result.json").exists():
        return
    assert observed(p/"result.json")==dict(setup=key,files=refs)
    has=int((p/"restart.json").is_file())
    if has:
        assert observed(p/"restart.json")==dict(setup=key,proof=digest(p/"result.json"),
                                             tests=len(rows),contacts=checks)
    decisions(meta,table,sets,has)


def emit():
    if not any(ROOT.glob("v2surpriser*/settings.json")):
        print("SURPRISER pending")
        return
    table=defaultdict(list)
    rows,code=cases(ROOT)
    assert sig(code)==ORIGINAL
    for i in (1,2,3):
        for a in MODELS:
            one(a,i,rows,table)
    print("SURPRISER",len(table["training"]),len(table["decisions"]))
    for tag,records in table.items():
        for j in range(0,len(records),840):
            report.output("surpriser_"+tag+"_%02d.csv"%(1+j//840),records[j:j+840])


if __name__=="__main__":
    emit()
