"""RINGREAD. Replay individual shifts from public synthetic outputs."""
import sys,random,functools
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import grover_cases as c
from test_propername_public import table
SEED=726521
MASKS={"all":(0,1,2,3),"voltage":(0,2),"delay":(1,3),"layer1":(0,1),"layer2":(2,3),
       "v1":(0,),"v2":(2,),"d1":(1,),"d2":(3,)}


def layouts():
    seq=random.Random(c.SALT).sample(range(23),23)
    return dict(around=[seq.index(j)for j in range(23)],permuted=random.Random(SEED).sample(range(23),23))


def parts(key,gru):
    if key=="none":return ()
    if gru:
        assert key=="all"
        return (0,)
    return MASKS[key]


def conditions(gru):
    return [("normal","none"),("sham","all")]+[(q,k)for q in ("reset","place","command")
                                                  for k in (("all",)if gru else MASKS)]


@functools.lru_cache(None)
def maps(kind):
    if kind in ("normal","reset","sham"):return list(range(115))
    assert kind in ("place","command")
    # 'place' changes only place. Hold command (column 1) fixed.
    keep=int(kind=="place")
    group=defaultdict(list)
    cards=c.deck()[1]
    for j,row in enumerate(cards):group[row[keep]].append(j)
    dest=[-1]*len(cards)
    for ids in group.values():
        if len(ids)>1:
            for j,t in zip(ids,ids[1:]+ids[:1],strict=True):
                assert cards[j][2]!=cards[t][2]
                dest[j]=t
    return dest


def grade(t):
    saved={(r["arm"],r["seed"],r["step"]):r for r in table("grover","series")if r["step"]in c.SAVES}
    success={(v["arm"],v["seed"]):v["robust"]for v in table("grover","results")}
    gold=[c.SYMBOLS[x]for x in c.labels("rc")[1]]
    key=lambda r:(r["arm"],r["seed"],r["step"])
    data=defaultdict(list)
    for v in t["exchanges"]:data[key(v)].append(v)
    displacements={}
    confirmed={(v["arm"],v["seed"])for v in t["fits"]if v["checked"]}
    assert set(data)=={(*k,j) for k in confirmed for j in c.SAVES}
    assert set(data)==set(map(key,t["profiles"]))and len(data)==len(t["profiles"])
    for q in t["profiles"]:
        a,i,j=k=key(q)
        ref=saved[k]
        assert ref["model"]==q["model"]and float(q["gap"])>=0
        for x in ("around_all","around_wrong","permuted_all","permuted_wrong"):
            assert 0<=float(q[x])<=1.000001
        normal=ref["monitor_answers"].replace(".","")
        assert len(normal)==len(gold)
        variants=data[k]
        assert [(v["kind"],v["mask"])for v in variants]==sorted(conditions(a in ("plain","gru")))
        drops={}
        for v in variants:
            kind,mask=v["kind"],v["mask"]
            z=v["choices"].replace(".","")
            assert len(z)==len(gold) and all(u in c.SYMBOLS for u in z)
            assert v["choices"]==c.code([c.SYMBOLS.index(u)for u in z])
            donor=maps(kind)
            if kind in ("normal","sham"):assert z==normal
            if mask=="all"and kind in ("command","place"):
                assert all(z[o]==normal[dest]for o,dest in enumerate(donor)if dest>=0)
            selected=[s for s,r in enumerate(donor)if r>=0]
            eligible=[s for s in selected if normal[s]==gold[s]and normal[donor[s]]==gold[donor[s]]]
            assert len(selected)
            mine=lambda g:sum(z[s]==gold[s]for s in g)
            twin=lambda g:sum(z[s]==gold[donor[s]]for s in g)
            follow=lambda g:sum(z[s]==normal[donor[s]]for s in g)
            gap=int(kind in ("command","place"))
            t["summary"].append(dict(seed=i,arm=a,step=j,kind=kind,mask=mask,n=len(selected),
                 self_right=mine(selected),other_right=twin(selected)if gap else -1,
                 follows=follow(selected),neither=len(selected)-mine(selected)-gap*twin(selected),
                 eligible=len(eligible),keep=mine(eligible),move=twin(eligible)if gap else -1,
                 neither_ok=len(eligible)-mine(eligible)-gap*twin(eligible)))
            if kind=="reset":drops[mask]=ref["monitor"]-mine(selected)
        if j==c.TOTAL:
            displacements[a,i]=dict(seed=i,arm=a,mastered=success[a,i],full=drops["all"],
                       voltage=drops.get("voltage",-999),delay=drops.get("delay",-999),
                       aligned=int(float(q["around_wrong"])-float(q["permuted_wrong"])>=.10))
    for k,v in sorted(displacements.items()):t["verdicts"].append(v)
    for a in c.MODES:
        rows=[v for (b,i),v in displacements.items()if b==a]
        if len(rows)==3:
            valid=all(z["mastered"]for z in rows)
            t["decisions"].append(dict(arm=a,valid=int(valid),alignment=int(valid and all(z["aligned"]for z in rows)),
                  **{k:int(valid and min(z[k]for z in rows)>=23)for k in ("full","voltage","delay")}))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t=defaultdict(list)
    for k in ("fits","profiles","exchanges"):t[k]=list(table("ringread",k))
    assert t["fits"]
    grade(t)
    for k in ("summary","verdicts","decisions"):assert t[k]==list(table("ringread",k))
    print("RINGREAD",len(t["profiles"]),t["decisions"])
