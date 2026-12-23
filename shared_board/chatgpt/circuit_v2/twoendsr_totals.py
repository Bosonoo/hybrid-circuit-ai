"""Reconstruct assignment and transfer decisions from public top choices."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twoendsr_cases as c
import twoends_totals as t
STUDY=c.ARMS+c.BASE
LEARN=("turn","tied","current")
SWAPS=set(c.TRANSFER)|set(c.TRANSFER.values())
KEYS=("mode","panel","j")


def winners(rows):
    assert len(rows)==384
    lookup={(r["j"],r["d"],r["q"]):r["exact"]for r in rows}
    return {(j,d)for j in range(24)for d in range(4)if all(lookup[j,d,q]for q in range(4))}


def crossing(stored,op,mode,panel,other):
    a=stored[mode,panel,op]
    b={(j,d^2)for j,d in stored[mode,other,op]}
    return dict(a=len(a),b=len(b),hold=len(a&b),only_first=len(a-b),only_second=len(b-a),neither=96-len(a|b))


def assemble(tables,i):
    rows=[z for z in tables["records"]if z["seed"]==i]
    saved={tuple(z[k]for k in KEYS):z for z in rows}
    assert len(saved)==len(rows)==len(STUDY)*len(c.ALL)*24
    stored={}
    summary={}
    for panel in c.ALL:
        exam=list(c.held(panel))
        for arm in STUDY:
            mode=t.modes(arm)
            if panel in SWAPS and arm in LEARN:mode+=("transfer","donor")
            truth={op:[]for op in mode}
            for j,group in enumerate(exam):
                row=saved[arm,panel,j]
                raw=dict(t.unpack(row))
                if "transfer"in mode:
                    assert len(row["alternative"])==112
                    for intervention,label in (("transfer","ordinary"),("donor","owner")):
                        raw[intervention]=dict(j=j,mode=label,choices=row["alternative"][:-49],
                                               ties=row["alternative"][-49:])
                else:assert not row["alternative"]
                for op in mode:
                    truth[op].extend(t.recover(raw[op],group))
                if arm in LEARN:
                    earlier=dict(t.unpack(saved["normal",panel,j]))
                    for op in mode:
                        a,b=raw[op],earlier[op if op in earlier else "ordinary"]
                        assert all(x[1:]==y[1:]for x,y in zip(a["choices"].split("."),b["choices"].split("."),strict=True))
                        assert all(a["ties"][n:n+2]==b["ties"][n:n+2]for n in range(2,49,3))
            for op,labels in truth.items():
                z=t.counts(labels)
                stored[arm,panel,op]=winners(labels)
                summary[arm,panel,op]=z
                tables["panels"].append(dict(seed=i,mode=arm,panel=panel,op=op,**z))
    prior=True
    for panel in c.ALL:
        yes=stored["turn",panel,"ordinary"]
        old=stored["normal",panel,"ordinary"]
        back=stored["both",panel,"ordinary"]
        tables["repaired"].append(dict(seed=i,panel=panel,ours=len(yes),normal=len(old),
                earlier=len(back),cured=len(yes-old),lost=len(old-yes),
                extra=len(yes-back),spoiled=len(back-yes)))
        if panel in c.old.prior.TESTS:prior&=len(yes)+3>=len(old)
    same=True
    for panel in c.old.CLAUSE:
        z=summary["turn",panel,"ordinary"]
        same&=(z["worlds"]>=80 and z["owner_pairs"]>=38 and z["groups"]>=16)
    total={}
    for panel,other in c.TRANSFER.items():
        for arm in STUDY:
            for op in (("ordinary","transfer","donor")if arm in LEARN else ("ordinary",)):
                q=crossing(stored,op,arm,panel,other)
                total[panel,arm,op]=q["hold"]
                tables["pairs"].append(dict(seed=i,mode=arm,panel=panel,op=op,**q))
    passes=lead=control=effect=True
    for panel in ("take","fresh_take","unknown_take"):
        def n(arm,op="ordinary"):return total[panel,arm,op]
        value=n("turn")
        margin=value-max(n(k)for k in ("current","tied","normal","both"))
        gru=value-n("gru")
        loss=value-n("turn","transfer")
        tables["contrast"].append(dict(seed=i,panel=panel,pairs=value,net=margin,gru=gru,drop=loss,
                 followed=n("turn","donor")))
        if panel!="unknown_take":
            lead&=margin>=20
            control&=gru>=10
            effect&=loss>=30
            passes&=value>=(80 if panel=="take"else 70)
    unknown=total["unknown_take","turn","ordinary"]>=70
    restricted=prior and same and passes and lead and control and effect
    tables["decision"].append(dict(seed=i,retention=int(prior),phrases=int(same),
        opposite=int(passes),lead=int(lead),gru=int(control),exchange=int(effect),
        verbs=int(unknown),restricted=int(restricted),passed=int(restricted and unknown)))
