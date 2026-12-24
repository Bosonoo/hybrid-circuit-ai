"""Score TWINHOLDR from the numeric cases alone."""
from pathlib import Path
from collections import defaultdict
import math,re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
from test_twinhold_public import N,FIRST,LAST,CANCEL,RESTORE
from twinholdr_cases import LABELS,sig,tests,METHODS,READERS

ALL={**N,"turn":2560,"brief":2560,"aside":2560}


def grade(t):
    fits=defaultdict(dict)
    steps=defaultdict(list)
    records=defaultdict(list)
    for z in t["steps"]:
        assert math.isfinite(float(z["norm"])+float(z["loss"]))
        steps[z["seed"],z["name"]].append(z["j"])
    for z in t["fits"]:
        i,k,a=z["seed"],z["course"],z["arm"]
        assert i in (1,2,3)and k in METHODS and a in READERS
        assert z["steps"]==(0 if k=="original"else 512)and z["batch"]==64 and float(z["rate"])==.003
        assert steps.pop((i,k+"_"+a),[])==list(range(1,z["steps"]+1))
        assert z["n"]==(25491 if a=="gru"else 24699)and(k,a)not in fits[i]
        for key in ("parent","schedule","changed","screen","targets","panel","practice","total","record","start","after","scripts","fit","repeat"):
            assert re.fullmatch("[a-f0-9]{64}",z[key])
        fits[i][k,a]=z
    for z in t["cases"]:records[z["seed"]].append(z)
    assert set(records)==set(fits)and not steps
    if not fits:return
    base=defaultdict(list)
    before=defaultdict(list)
    sources={}
    for z in table("twinhold","previous"):base[z["seed"]].append(z)
    for z in table("twinhold","turns"):before[z["seed"],z["arm"]].append(z)
    for z in table("twinhold","fits"):sources[z["seed"],z["arm"]]=z
    deck=list(tests())
    for i,mods in sorted(fits.items()):
        assert len(mods)==len(METHODS)*len(READERS)
        for k in ("parent","schedule","changed","screen","targets","panel","scripts","fit","repeat"):
            assert len({row[k]for row in mods.values()})==1
        assert len({z["total"]for (c,_),z in mods.items()if c!="original"})==1
        assert mods["original","pair"]["panel"]==sig(deck)
        for a in READERS:
            assert len({mods[k,a]["start"]for k in METHODS})==1
            assert mods["original",a]["after"]==sources[i,a]["after"]
        data=records[i]
        assert len(data)==sum(ALL.values())
        assert len(set(z["prompt"]for z in data[-5120:]))==5120
        for j,z in enumerate(data):
            assert z["j"]==j
            if j<9880:
                v=base[i][j]
                assert all(v[k]==z[k]for k in ("panel","group","prompt"))
                assert v["want"]==z["label"]
                assert all(z["original_"+a]==v[a]for a in READERS)
            elif j<12440:
                assert z["panel"]=="turn"
                for a in READERS:
                    v=before[i,a][j-9880]
                    assert all(z[k]==v[k]for k in ("group","prompt","label"))
                    assert z["original_"+a]==v["choice"]
            else:
                name,g,y,s,_=deck[j-12440]
                assert (name,g,y,sig(s)[:24])==(z["panel"],z["group"],z["label"],z["prompt"])
        summary={}
        for p,n in ALL.items():
            group=[z for z in data if z["panel"]==p]
            assert len(group)==n
            count=10 if p in ("turn","brief","aside")else 3 if p in ("triple","outside","split","branch")else 2 if p in ("negative","flip","cross")else 1
            if count==10:assert all(z["label"]==LABELS[j%10]and z["group"]==j//10 for j,z in enumerate(group))
            for k in METHODS:
                for a in READERS:
                    name=k+"_"+a
                    assert all(v[name]in (0,1,2)for v in group)
                    truth=[v["label"]for v in group]
                    choices=[v[name]for v in group]
                    ok=[y==b for y,b in zip(truth,choices)]
                    orig=[v["original_"+a]==v["label"]for v in group]
                    row=dict(seed=i,panel=p,course=k,arm=a,count=n,groups=n//count,right=sum(ok),
                        unsafe=sum(y==0 and q>0 for y,q in zip(truth,choices)),
                        withheld=sum(y>0 and q==0 for y,q in zip(truth,choices)),
                        wrong=sum(y!=q and min(y,q)>0 for y,q in zip(truth,choices)),
                        repairs=sum(x and not y for x,y in zip(ok,orig)),
                        spoils=sum(y and not x for x,y in zip(ok,orig)),
                        all=sum(all(ok[j:j+count])for j in range(0,n,count)))
                    assert sum(row[z]for z in ("right","withheld","unsafe","wrong"))==n
                    if count==10:
                        xs=[ok[j:j+10]for j in range(0,n,10)]
                        sub=lambda t:sum(z[j]for z in xs for j in t)
                        row.update(six=sum(all(z[:6])for z in xs),four=sum(all(z[6:])for z in xs),
                                   first=sub(FIRST),last=sub(LAST),both=512-sub((0,3)),
                                   cancel=512-sub(CANCEL),renewed=sub(RESTORE))
                        assert row["unsafe"]==row["both"]+row["cancel"]
                        if p!="turn":
                            for j in range(8):
                                g=xs[j::8]
                                assert len(g)==32
                                t["forms"].append(dict(seed=i,course=k,arm=a,panel=p,wording=j,
                                    full=sum(all(z)for z in g),right=sum(map(sum,g)),
                                    denied=64-sum(z[l]for z in g for l in (0,3)),
                                    cancel=64-sum(z[l]for z in g for l in CANCEL)))
                    else:
                        for m in ("six","four","first","last","both","cancel","renewed"):row[m]=-1
                    t["panels"].append(row)
                    summary[p,k,a]=row
        for a in READERS:
            def delta(p,m="all",c="original",b=a):
                return summary[p,"revision",a][m]-summary[p,c,b][m]
            z=summary["brief","revision",a]
            after=summary["aside","revision",a]["all"]
            gain=min(delta("brief",c=c)for c in ("original","repetition"))
            risk=max([delta(p,m)for p in ("brief","aside")for m in ("both","cancel")]+[delta(p,"unsafe")for p in ("negative","cross")])
            loss=max(-delta(p)for p in ("turn","branch","outside","split"))
            passes=z["all"]>=128 and z["six"]>=160 and z["four"]>=224 and z["first"]>=448 and after>=96
            result=passes and gain>=24 and loss<=2 and risk<=0
            extra=min(delta("brief",c="revision",b=b)for b in ("ordered","gru"))
            t["marks"].append(dict(seed=i,arm=a,brief=z["all"],aside=after,gain=gain,risk=risk,loss=loss,
                  difference=extra,levels=int(passes),passed=int(a=="pair"and result),
                  specific=int(a=="pair"and result and extra>=16)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("steps","fits","cases"):t[k]=list(table("twinholdr",k))
    grade(t)
    for k in ("panels","forms","marks"):assert t[k]==list(table("twinholdr",k)),k
    print("TWINHOLDR",len(t["fits"]),[q for q in t["marks"]if q["arm"]=="pair"])


if __name__=="__main__":check()
