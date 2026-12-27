"""ECHOQUILL. Public paired recount. First matched problem after announcement only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bookcloth_counts import rows,buckets
from echoquill_cases import pin,deck,PIN,ARMS,MODES,ITEMS
STUDY="echoquill"
FIELDS=("matched","foreign",*(a+"_"+b for a in ("self","donor","wanted")
                              for b in ("need","used","effect","chain")))
FIXED=("j","tool","target","alternative","partner","prefix","sentence","original","protected",
       "announced","correct","eligible","early","size")
COMPARE=("matched","foreign","self_need","self_chain","donor_need","donor_used","donor_effect",
         "donor_chain","wanted_need","wanted_used","wanted_effect","wanted_chain","stop")


def count(i,a,mode,baseline,tab):
    for u,v in zip(baseline,tab,strict=True):
        assert all(u[k]==v[k]for k in FIXED)
        assert v["changed"]==int(v["first"]>0)==int(u["tail"]!=v["tail"])==int(u["output"]!=v["output"])
        assert v["overridden"]>=v["early_stop"]>=0
        assert v["ticks"]==128 or v["stop"]
        if mode=="sham"or not v["eligible"]:
            assert not v["overridden"]and not v["changed"]
            assert all(v[k]==u[k]for k in (*FIELDS,"raw","proposals","bad","ties","stop"))
        assert v["matched"]==v["foreign"]+v["self_need"]+v["donor_need"]
        if not v["announced"]:assert not any(v[k]for k in FIELDS)
        if v["tool"]==v["target"]:
            assert all(v["self_"+k]==v["wanted_"+k]for k in ("need","used","effect","chain"))
    header=dict(seed=i,arm=a,mode=mode,n=len(tab))
    panel=dict(**header,**{k:sum(v[k]for v in tab)for k in
        ("announced","eligible","early","correct","overridden","early_stop","stop","ties","bad","changed",*FIELDS)})
    comparisons=[]
    for which in ("eligible","early"):
        pairs=[(u,v)for u,v in zip(baseline,tab,strict=True)if u[which]]
        d=dict(**header,subset=which,support=len(pairs),changed=sum(v["changed"]for u,v in pairs))
        for key in COMPARE:
            x=sum(u[key]for u,v in pairs)
            y=sum(v[key]for u,v in pairs)
            up=sum(v[key]>u[key]for u,v in pairs)
            down=sum(v[key]<u[key]for u,v in pairs)
            assert y-x==up-down
            for metric,value in zip(("base","new","up","down","net"),(x,y,up,down,y-x),strict=True):
                d[key+"_"+metric]=value
        comparisons.append(d)
    return panel,comparisons


def decision(d):
    assert d["arm"]=="before"and d["subset"]=="early"
    enough=int(d["support"]>=16)
    problem=int(enough and d["donor_need_net"]>=4)
    chain=int(problem and d["donor_chain_net"]>=2)
    return dict(seed=d["seed"],arm=d["arm"],mode=d["mode"],primary=int(d["mode"]=="echo"),n=d["n"],
                support=d["support"],enough=enough,changed=d["changed"],need=d["donor_need_net"],
                chain=d["donor_chain_net"],self_loss=-d["self_need_net"],other=d["foreign_net"],
                wanted_up=d["wanted_need_up"],wanted_down=d["wanted_need_down"],passes=problem,strong=chain)


def total(runs,items):
    assert runs and pin(deck())==PIN
    root=buckets(rows("writers","keystone"),"seed","arm")
    groups=buckets(items,"seed","arm")
    assert len({(r["seed"],r["arm"])for r in runs})==len(runs)==len(groups)
    panels=[]
    changes=[]
    decisions=[]
    for run in runs:
        i,a=tag=run["seed"],run["arm"]
        assert i in (1,2,3)and a in ARMS
        ref,=root[tag]
        assert run["source"]==ref["exam"]and run["model"]==ref["model"]and run["deck"]==PIN
        assert run["peak"]<6.5*2**30 and run["ticks"]>0
        raw=groups[tag]
        assert pin(raw)==run["observed"]
        by=buckets(raw,"mode")
        assert set(by)=={(q,)for q in MODES}
        baseline=by["sham",]
        assert [q["j"]for q in baseline]==list(range(48))
        for j,b in enumerate(baseline):
            assert b["tool"]in range(len(ITEMS)+1)and b["original"]==b["output"]
            assert b["target"]==sorted(ITEMS).index(deck()[j][2][0][0])+1
            assert b["announced"]==int(b["tool"]!=0)==int(b["prefix"]>0)==int(b["sentence"]>0)
            assert b["eligible"]==int(b["size"]>0)==int(b["alternative"]!=0)
            assert b["early"]==int(b["eligible"]and b["sentence"]<=2)
            assert b["correct"]==int(b["tool"]==b["target"])
            d=b["partner"]
            assert d//12==j//12 and 0<=d<48
            assert (d!=j)==bool(b["eligible"])
            if d!=j:
                assert baseline[d]["tool"]==b["alternative"]!=b["tool"]and b["tool"]
                assert b["size"]==baseline[d]["size"]
        for mode in MODES:
            panel,contrast=count(i,a,mode,baseline,by[mode,])
            panels.append(panel)
            changes.extend(contrast)
            if a=="before"and mode!="sham":
                decisions.append(decision(contrast[1]))
    return dict(summary=panels,contrast=changes,decision=decisions)


def verify():
    data=total(list(rows("runs",STUDY)),list(rows("items",STUDY)))
    for k,v in data.items():assert v==list(rows(k,STUDY))
    for row in data["decision"]:
        if row["mode"]in ("echo","continuous"):
            print("ECHOQUILL",row["seed"],row["mode"],"eligible, changed, net problem, chain",
                  row["support"],row["changed"],row["need"],row["chain"])


if __name__=="__main__":verify()
