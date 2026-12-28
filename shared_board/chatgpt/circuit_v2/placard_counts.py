"""PLACARD. Public recount of practice, control contacts and all comparisons."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from placard_cases import ARMS,PANELS,FRESH,STEPS,base,seal,pin,hashset,ask
from sluicer_counts import FIELDS,NUMBERS,buckets,rows,changed

ALL=("previous","sentence",*ARMS)
TABLES=("runs","steps","items","previous","challenge")
NEW=tuple(side+"_"+k for k in FRESH for side in ("same","later"))


def total(runs,steps,items,previous,challenge):
    groups=[buckets(rows0,"seed","arm")for rows0 in (steps,items,previous,challenge)]
    assert runs and all(len(t)==len(runs)for t in groups)
    held=seal()
    base_runs={v["seed"]:v for v in rows("runs","sluicer")}
    earlier={(v["seed"],v["panel"],v["j"]):v for v in rows("items","sluicer")if v["mode"]=="site"}
    summary=[];diff=[];gate=[];overview=[];train=[]
    for (i,),col in buckets(runs,"seed").items():
        assert tuple(x["arm"]for x in col)==ALL
        assert len({x["model"]for x in col})==6 and len({x["source"]for x in col})==1
        pri=base_runs[i]
        panels={};stats={};entry={}
        for r in col:
            a=r["arm"];header=dict(seed=i,arm=a)
            assert r["reference"]==pri["exam"]and r["deck"]==held
            if a=="sentence":assert r["model"]==pri["model"]
            course,data,old,stop=(v[i,a]for v in groups)
            for g,k in zip((course,data,old,stop),TABLES[1:],strict=True):assert pin(g)==r[k]
            assert len(old)==264 and len(stop)==192
            if a in ARMS:
                assert len(course)==STEPS and r["replay"]==10 and r["first"]==col[0]["model"]
                assert [v["j"]for v in course]==list(range(1,STEPS+1))
                assert r["adjust"]==1099 if a.startswith("head")else r["adjust"]>1099
                assert r["course"]==hashset(x["examples"]for x in course)
                assert sum(x["valid"]for x in course)==r["words"]
                assert course[-1]["model"]==r["model"]
                for j in range(0,STEPS,80):
                    keys="n valid open live choice cues query posted linked".split()
                    train.append(dict(**header,last=j+80,**{k:sum(v[k]for v in course[j:j+80])for k in keys}))
            else:assert len(course)==1 and r["adjust"]==0
            block=buckets(data,"panel")
            assert tuple(p[0]for p in block)==PANELS
            for p in PANELS:
                g=block[p,];panels[a,p]=g
                assert [v["j"]for v in g]==list(range(48,96))
                for v in g:
                    assert v["prompt"]==pin(ask(base.deck()[v["j"]],p))
                    assert all(v[k]in (0,1)for k in FIELDS)
                    assert v["internal"]==v["tool"]*v["actor"]*v["site"]
                    assert v["whole"]==int((1-v["opened"]if p=="original_quiet"else v["internal"])
                        and v["later"]and not (v["opening"]or v["demo"]or v["late"]))
                    if a=="sentence"and p in base.PANELS:
                        snap=earlier[i,p,v["j"]]
                        assert all(snap[k]==v[k]for k in ("answer","receipt","anchor",*FIELDS))
                score={k:sum(v[k]for v in g)for k in FIELDS}
                pairs=sum(g[j]["internal"]*g[j+2]["internal"]for j in range(48)if j%4<2)
                q=dict(**header,panel=p,n=len(g),**score,opposed=pairs,
                    groups=sum(all(v["internal"]for v in g[j:j+4])for j in range(0,48,4)),
                    bank=sum(v["internal"]*v["swap"]for v in g),
                    **{k:round(sum(v[k]for v in g)/48)for k in NUMBERS})
                stats[a,p]=q;summary.append(q)
            both=lambda k:[panels[a,p+"_"+k]for p in ("same","later")]
            pairs=[(u,v)for k in FRESH for u,v in zip(*both(k),strict=True)]
            new=[stats[a,p]for p in NEW]
            entry[a]=dict(**header,act=stats[a,"old"]["internal"],changed=stats[a,"changed"]["internal"],
                 split=stats[a,"original_split"]["internal"],reword=stats[a,"original_reword"]["internal"],
                 switch=stats[a,"original_switch"]["internal"],quiet=stats[a,"original_quiet"]["opened"],
                 low=min(z["internal"]for z in new),four=min(z["groups"]for z in new),
                 same=sum(u["internal"]for u,v in pairs),later=sum(v["internal"]for u,v in pairs),
                 matching=sum(u["internal"]*v["internal"]*v["swap"]for u,v in pairs),
                 complete=sum(u["whole"]*v["whole"]*v["swap"]for u,v in pairs),
                 regress=sum(int(v["use"]or v["hold"])for v in old),
                 unwanted=sum(1-v["rejected"]for v in stop),opposed=sum(v["paired"]for v in stop))
            overview.append(entry[a])
        for j in (2,3):
            assert col[j]["course"]==col[j+2]["course"]and col[j]["words"]==col[j+2]["words"]
        for a in ARMS:
            errors=0
            for ref in ("previous","sentence",a.split("_")[0]+"_narrow"):
                for p in PANELS:
                    for k in ("internal","whole","later","swap"):
                        d=changed(panels[ref,p],panels[a,p],k)
                        if ref=="sentence"and p in base.PANELS and k in ("internal","later")and p!="original_quiet":
                            errors=max(errors,d["spoils"])
                        if ref=="previous"and p in ("old","original_split")and k=="internal":
                            errors=max(errors,d["spoils"])
                        diff.append(dict(seed=i,arm=a,control=ref,panel=p,key=k,**d))
            x=entry[a];narrow=entry[a.split("_")[0]+"_narrow"]
            fresh=int(x["low"]>=40 and x["four"]>=8)
            stay=int(errors<=2 and min(x["act"],x["split"])>=46)
            quiet=int(x["quiet"]==x["regress"]==x["unwanted"]==0)
            gain=x["matching"]-narrow["matching"]
            gate.append(dict(seed=i,arm=a,fresh=fresh,loss=errors,kept=stay,quiet=quiet,gain=gain,
                passed=int(fresh and stay and quiet and(gain>=24 if a.endswith("_range")else True))))
    return dict(summary=summary,changes=diff,overview=overview,curves=train,gate=gate)


def verify():
    v=total(*(list(rows(k,"placard"))for k in TABLES))
    for k,g in v.items():assert list(rows(k,"placard"))==g,k
    for r in v["gate"]:print("PLACARD",r)


if __name__=="__main__":verify()
