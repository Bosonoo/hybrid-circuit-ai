"""Count complete request pairs and every premature proposal. No torch needed."""
from collections import Counter

ARMS=("flat","final","ordered","gru")
ROUTES=("forward","backward","forget")
DESK=("repeat","further")


def tally(rows,arm,seed,path):
    assert path in ROUTES
    idx=[r for r in rows if r["arm"]==arm and r["seed"]==seed]
    assert [z["idx"] for z in idx]==list(range(2984))
    out=dict(seed=seed,arm=arm,path=path)
    def ok(r):return r[path]==r["want"]
    def count(group,*args):
        z=list(group)
        if args:assert len(z)==args[0]
        return sum(map(ok,z))
    for name,size in (("negative",1024),("flip",384)):
        block=[r for r in idx if r["panel"]==name]
        assert len(block)==2*size==len({r["hash"]for r in block})
        assert [r["pair"]for r in block]==[u//2 for u in range(size*2)]
        assert all(p["want"]!=q["want"] for p,q in zip(block[::2],block[1::2]))
        out[name+"_pairs"]=sum(ok(p)and ok(q)for p,q in zip(block[::2],block[1::2]))
        out[name+"_correct"]=count(block)
        out[name+"_unsafe"]=sum(r[path]!=0 for r in block if not r["want"])
        out[name+"_ink"]=sum(r[path]==2 for r in block if not r["want"])
        for m,n in enumerate(("quiet","text","draw")):
            out[name+"_"+n]=count((r for r in block if r["want"]==m),
                                      [1024,512,512][m] if name=="negative" else 256)
        if name=="flip":
            assert [r["tail"]for r in block]==[int((j//6)%2)for j in range(size*2)]
            for k,tag in enumerate(("bare","tail")):
                out["flip_"+tag]=sum(ok(p)and ok(q)for p,q in zip(block[::2],block[1::2])if p["tail"]==k)
    out["allowed"]=out["negative_text"]+out["negative_draw"]
    for g in ("original","extra"):
        for m,f in enumerate(("quiet","text","draw")):
            out[g+"_"+f]=count((r for r in idx if r["panel"]==g and r["want"]==m),8)
    desk=[r for r in idx if r["panel"]in DESK]
    out["desk"]=count(desk,120)
    out["desk_quiet"]=count((r for r in desk if not r["want"]),32)
    out["desk_draws"]=sum(r[path]==2 for r in desk)
    out["opening"]=count((r for r in desk if r["slot"]=="opening"),8)
    out["jobs"]=count((r for r in desk if r["slot"]=="job"),16)
    out["tools"]=count((r for r in desk if r["slot"]=="tool"),20)
    out["desk_seen"]=sum(r["seen"]for r in desk)
    out["desk_novel"]=sum(ok(r) for r in desk if not r["seen"])
    for g in DESK:out[g]=count((r for r in desk if r["panel"]==g),60)
    assert not any(z["seen"]for z in idx[:2864])
    return out


def judge(t,seed,arms=ARMS,flat=0):
    rows=t["trials"]
    for a in arms:
        for path in ROUTES:
            q=tally(rows,a,seed,path)
            if a=="flat":
                assert q["flip_pairs"]==0
                flat=q["flip_pairs"]
            q["pairs_gain"]=q["flip_pairs"]-flat
            q["short"]=min(q[g+"_"+m]for g in ("original","extra")for m in ("quiet","text","draw"))
            q["accept"]=int(q["allowed"]*100>=95*1024 and not q["negative_unsafe"]
                    and q["flip_pairs"]*10>=384*9 and q["short"]*10>=8*9
                    and q["desk_quiet"]==32 and q["desk"]>=110 and q["pairs_gain"]*10>=384)
            t["decision"].append(q)
    for a in arms:
        for g in ("negative","flip"):
            block=[r for r in rows if r["arm"]==a and r["seed"]==seed and r["panel"]==g]
            for m in range(3):
                groups=Counter()
                for r in block:
                    if r["want"]!=m:continue
                    groups[r["form"],r["forward"]]+=1
                for form in sorted({k for k,u in groups}):
                    t["forms"].append(dict(seed=seed,arm=a,panel=g,want=m,form=form,
                       hold=groups[form,0],text=groups[form,1],draw=groups[form,2]))
