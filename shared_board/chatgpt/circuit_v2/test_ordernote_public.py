"""Audit ORDERNOTE matches, wrong recipients and paired order effects from public rows."""
from pathlib import Path
import csv,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ordernote_cases as b

def recount(rows):
    rows=[dict(r,**{k:int(r[k]) for k in ("j","person","device","verb","result","quiet","blocked",
              "opposite_person","opposite_device","opposite_verb","opposite_result")})for r in rows]
    keyed={(x["mode"],x["group"],x["j"]):x for x in rows}
    assert len(rows)==len(keyed)==576
    index=[(k,j)for k in b.c.GROUPS for j in range(12)]
    totals,changes=[],[]
    for k,j in index:
        for mode in b.MODES:
            r=keyed[mode,k,j]
            for t in ("person","device","verb","result"):
                assert min(r[t],r["opposite_"+t])>=0 and r[t]+r["opposite_"+t]<=1
            assert r["quiet"]in (0,1) and r["blocked"]>=0
            if mode=="taught":
                assert r["outcome"]==keyed["early" if (j//4)%2 else "late",k,j]["outcome"]
            if mode in ("blind","early_plain","late_plain"):
                assert r["outcome"]==keyed[mode,k[:2]+"0",j]["outcome"]
    for m in b.MODES:
        def val(t,x=m):return sum(keyed[x,k,j][t]for k,j in index)
        def pairs(t,x=m,offset=0):
            return sum(keyed[x,k,j][t]*keyed[x,k[:offset]+"1"+k[offset+1:],j][t]
                       for k,j in index if k[offset]=="0")
        totals.append(dict(mode=m,n=len(index),**{t:val(t)for t in ("person","device","verb","result","quiet",
                   "opposite_person","opposite_device","opposite_verb","opposite_result","blocked")},
                   both=pairs("person"),both_device=pairs("device",offset=1),
                   same_name=sum(keyed[m,k,j]["helper"]==keyed[m,"1"+k[1:],j]["helper"]
                                    for k,j in index if k[0]=="0")))
        for prior in dict.fromkeys(["blind","taught",*(["late"+m[5:]]if m.startswith("early")else []),
                                     *([m+"_plain"]if m in ("early","late")else [])]):
            if prior==m:continue
            def flip(t,yes,no):return sum(keyed[yes,k,j][t]*(1-keyed[no,k,j][t])for k,j in index)
            for name in ("person","device","verb","result","quiet"):
                repair,spoil=flip(name,m,prior),flip(name,prior,m)
                assert repair-spoil==val(name)-val(name,prior)
                changes.append(dict(mode=m,prior=prior,kind=name,repair=repair,spoil=spoil,
                    gained=repair-spoil,pair_diff=pairs(name)-pairs(name,prior),n=len(index)))
    by={q["mode"]:q for q in totals}
    def advantage(m,n,k):return by[m][k]-by[n][k]
    lead=int(all(advantage("early"+s,"late"+s,"person")>=24 and
                 advantage("early"+s,"late"+s,"both")>=8 for s in ("","_plain")))
    trial=dict(primacy=lead,early_content=int(advantage("early_plain","early","person")>=16),
               late_content=int(advantage("late_plain","late","person")>=16))
    return totals,changes,[trial]


def rows(name):
    for f in sorted((Path(__file__).resolve().parent/"metrics").glob(name+"_[0-9][0-9][0-9].csv")):
        with f.open(newline="",encoding="utf-8-sig")as h:yield from csv.DictReader(h)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    reports=list(rows("ordernote_runs"))
    cases=list(rows("ordernote_items"))
    assert len(cases)==576*len(reports)>0 and len(set(u["seed"]for u in reports))==len(reports)
    old={(q["seed"],q["mode"],q["group"],int(q["j"])):q for q in rows("fieldkit_items")}
    parents={q["seed"]:q["writer"]for q in rows("fieldkit_runs")}
    first={}
    for run in reports:
        i=run["seed"]
        assert run["cases"]==b.PIN and run["signals"]==b.SIGNALS and parents[i]==run["writer"]
        replies=[r for r in cases if r["seed"]==i]
        for r in replies:
            key=(r["mode"],r["group"],int(r["j"]))
            assert first.setdefault(key,r["case"])==r["case"]
            if key[0]in b.c.MODES:
                source=old[i,*key]
                for name in ("immediate","person","device","verb","result","quiet","case"):
                    assert source[name]==r[name]
        for k,v in zip(("summary","changes","decisions"),recount(replies),strict=True):
            have=[r for r in rows("ordernote_"+k)if r["seed"]==i]
            assert have==[dict(seed=i,**{x:str(y)for x,y in t.items()})for t in v]
        print("ORDERNOTE",i,len(replies),"cases reproduced")
