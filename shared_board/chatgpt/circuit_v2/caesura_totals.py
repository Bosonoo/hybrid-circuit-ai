"""Integer CAESURA primary comparisons from 16 three-way answers per row."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from caesura_cases import held,ARMS,TESTS,BASE,MAIN
from wickerr_totals import recover,counts,MODES,ROLES,encode,paired

ALL=ARMS+tuple("original_"+k for k in BASE)


def modes(arm):
    return MODES[:1]if arm.removeprefix("original_")=="gru"else MODES


def summarize(data,i,arms):
    rec={(r["arm"],r["panel"],r["mode"],r["j"]):r for r in data["receipts"]if r["seed"]==i}
    assert len(rec)==sum(len(modes(a))*len(TESTS)*24 for a in arms)
    panels={}
    sampled={p:list(held(p))for p in TESTS}
    for a in arms:
        for p in TESTS:
            for m in modes(a):
                entries=[]
                for j,group in enumerate(sampled[p]):
                    row=rec[a,p,m,j]
                    if m=="sham":
                        actual=rec[a,p,"ordinary",j]
                        assert all(row[k]==actual[k]for k in ("choices","ties","proof","record"))
                    entries.extend(recover(row,group))
                z=counts(entries)
                panels[a,p,m]=z
                data["panels"].append(dict(seed=i,arm=a,panel=p,mode=m,**z))
    if set(arms)!=set(ALL):return
    quality=mechanism=timing=lead=True
    for p in TESTS:
        def one(a,m="ordinary"):return panels[a,p,m]
        current=one("both")
        good=current["worlds"]>=80 and current["owner_pairs"]>=38 and current["groups"]>=16
        pairs=current["owner_pairs"]-one("pooled")["owner_pairs"]
        transfer=one("both","owner")["pair_item"]
        direct=pairs>=12 and transfer>=35
        group=current["groups"]-one("gru")["groups"]
        delta=lambda a:current["worlds"]-one(a)["worlds"]
        initial=delta("original_window")
        late=delta("late")
        if p in MAIN:
            quality&=good
            mechanism&=direct
            if p!="common":lead&=group>=5
        if p=="far":
            timing&=min(initial,late)>=15
            inquiry=delta("memory")
            binding=delta("query")
        if p in ("common","novel"):
            timing&=min(initial,late)>=-3
        data["contrasts"].append(dict(seed=i,panel=p,required=int(p in MAIN),
            worlds=current["worlds"],pairs=current["owner_pairs"],groups=current["groups"],
            pool_gain=pairs,donor=transfer,lead=group,delta=initial,late=late,
            inquiry=delta("memory"),binding=delta("query"),quality=int(good),mechanism=int(direct)))
    data["decision"].append(dict(seed=i,ability=int(quality),links=int(mechanism),
         timing=int(timing),inquiry=int(timing and inquiry>=10),binding=int(timing and binding>=10),
         comparative=int(lead),passed=int(quality and mechanism and timing),
         comparison=int(quality and mechanism and timing and lead)))
