"""LINEPROOF. Confirm elective gains and what the next sentence actually says."""
from collections import defaultdict
from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinlight as ref
import nextline as guard
from twinlight import actors,case,read,digest,write,ROOT,EVENTS,readouts
from selfname_cases import grade

POLICIES=("direct","chosen","own","other","blank")
ROUTES=("original","release")


def retained(h,a,i,k):
    assert k in ROUTES
    main=h/("v2marginalia"+a+str(i))
    p=main if k=="original" else h/("v2marginaliar"+a+str(i))
    if not (p/"restart.json").is_file():
        return None
    evidence=ref.inspect(h,a,i,True)[2]
    here=read(p/"result.json")
    assert read(p/"restart.json")["source"]==digest(p/"result.json")
    if k=="release":
        assert here["old"]==digest(main/"result.json") and here["setup"]==digest(p/"settings.json")
    view=read(main/"fit.json")["weights"]["learned"]
    trials=[]
    pairs=[]
    for ix,(panel,orig,old_signs,old_raw) in enumerate(evidence):
        q=read(p/(panel+".json"))
        raw=read(p/(panel+".private"))
        assert q["words"]==digest(p/(panel+".private"))
        assert here["tests" if k=="original" else "panels"][ix]==digest(p/(panel+".json"))
        for j,item in enumerate(case.rows(panel)):
            for d in case.DRAWS:
                note=dict(actor=a,seed=i,gate=k,panel=panel,j=j,draw=d)
                records=raw[str(d)]
                names=[case.origin(case.kind(panel),item,orig[str(v)]["opening"][j]) for v in (d,1-d)]
                original,other=names
                difference=int(bool(original and other and original!=other))
                taken=orig[str(d)]["opening"][j]["text"]
                display={}
                for event in EVENTS:
                    y=readouts(panel,d,j,event,orig,q,raw,view)
                    z=readouts(panel,d,j,event,orig,old_signs,old_raw,view)
                    assert (y["read"],y["sig"],y["base"])==(z["read"],z["sig"],z["base"])
                    display[event]=y
                    if event not in ("natural","continue"):
                        continue
                    raw_choices={key:records[event][key][j] for key in POLICIES}
                    alt=grade(item,"line",raw_choices["other"],other,original)["exact"]
                    for key,reply in raw_choices.items():
                        ok=grade(item,"line",reply,original,other)["exact"]
                        if key in ("direct","chosen","own","blank"):
                            assert ok==y[{"chosen":"right","own":"light"}.get(key,"base")]
                        credit=int(key in ("chosen","own") and ok and not y["base"] and alt and difference)
                        metrics=guard.inspect(taken,reply["text"],item,original,ok)
                        trials.append(dict(**note,event=event,route=key,distinct=difference,
                          read=y["read"],proof=y["proof"],fixed=(1-y["base"])*ok,
                          hurt=y["base"]*(1-ok),strict=credit,changed=credit*metrics["varied"],
                          event_off_form=credit*metrics["external_fresh"],**metrics))
                x,y=display["hypothesis"],display["change"]
                # The same final question follows the two preceding turns.
                assert x["sig"][:2]==y["sig"][:2]
                values={}
                for tag,z in (("maybe",x),("actual",y)):
                    for field in ("read","base","right","light"):
                        values[tag+"_"+field]=z[field]
                    values[tag+"_best"]=max(z["base"],z["light"])
                    values[tag+"_hurt"]=z["base"]*(1-z["light"])
                    values[tag+"_repair"]=(1-z["base"])*z["light"]
                    values[tag+"_chosen_hurt"]=z["base"]*(1-z["right"])
                    values[tag+"_chosen_repair"]=(1-z["base"])*z["right"]
                for field in ("read","base","right","light","best"):
                    values["both_"+field]=values["maybe_"+field]*values["actual_"+field]
                values.update(maybe_only=x["read"]*(1-y["read"]),actual_only=y["read"]*(1-x["read"]),
                     must_separate=int(x["delta"]*y["delta"]==-1),
                     beyond_shared=values["both_best"]-max(values["both_base"],values["both_light"]))
                pairs.append(dict(**note,reference=case.signature([x["proof"],y["proof"]]),**values))
    assert len(trials)==480 and len(pairs)==48
    for r in here["totals"]:
        t={"direct":"direct","always":"own","learned":"chosen"}.get(r["method"])
        if t is None:
            continue
        if r["event"] in ("natural","continue"):
            sub=[x for x in trials if x["event"]==r["event"] and x["route"]==t]
            for key,b in (("score","result"),("fixed","fixed"),("hurt","spoiled"),("strict","use")):
                assert len(sub)==48 and sum(x[key] for x in sub)==r[b],(a,i,k,key,b,r)
        if r["event"] in ("hypothesis","change"):
            name={"hypothesis":"maybe","change":"actual"}[r["event"]]+"_"
            field={"direct":"base","chosen":"right","own":"light"}[t]
            assert sum(x[name+field] for x in pairs)==r["result"]
    return trials,pairs


def groups(items,keys,fields):
    bins=defaultdict(list)
    for x in items:
        bins[tuple(x[key] for key in keys)].append(x)
    for labels,rows in bins.items():
        yield dict(**dict(zip(keys,labels,strict=True)),total=len(rows),
                   **{key:sum(x[key] for x in rows) for key in fields},receipt=case.signature(rows))


def report(h):
    lines=[]
    pairs=[]
    for a,i in actors(h):
        for k in ROUTES:
            outcome=retained(h,a,i,k)
            if outcome:
                lines.extend(outcome[0])
                pairs.extend(outcome[1])
    summary=list(groups(lines,("actor","seed","gate","panel","event","route"),
             "distinct read score fixed hurt strict word_copy valid_form preserved varied external mental external_fresh changed event_off_form".split()))
    compare=list(groups(pairs,("actor","seed","gate"),list(pairs[0])[7:]))
    return dict(items=lines,conflicts=pairs,lines=summary,control=compare)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h",type=Path)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--build",action="store_true")
    mode.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    docs=report(args.h)
    for k,v in docs.items():
        print(k,len(v),case.signature(v))
        if args.build or args.verify:
            for a,i in actors(args.h):
                rs=[x for x in v if x["actor"]==a and x["seed"]==i]
                write(ROOT/("metrics/lineproof_"+k+"_"+a+str(i)+".csv"),rs,args.build)
    for r in docs["lines"]:
        if r["route"]=="own" and r["event"]=="natural" and r["panel"]=="begin":
            print(*(r[k] for k in ("actor","seed","gate","score","fixed","hurt","strict",
                                   "varied","external_fresh","changed","event_off_form")))


if __name__=="__main__":
    main()
