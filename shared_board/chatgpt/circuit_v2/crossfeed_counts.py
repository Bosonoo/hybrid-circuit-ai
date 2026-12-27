"""Recount CROSSFEED against the ordinary authenticated DISTAFF outputs."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import storyfork_counts as judge
from loom_counts import rows,buckets

MODES=("normal","sham","erase","exchange","strong","opening")


def compare(pairs,k):
    plus=sum(q[k]>p[k]for p,q in pairs)
    minus=sum(q[k]<p[k]for p,q in pairs)
    return plus,minus


def recalculate(table):
    prior=buckets([r for r in rows("trials","distaff")if r["arm"]=="held"],"seed","panel")
    fits=buckets([r for r in rows("runs","distaff")if r["arm"]=="held"],"seed")
    z=buckets(table["items"],"seed","panel","mode")
    result=defaultdict(list)
    assert table["runs"]and len(z)==len(table["runs"])*18
    for run in table["runs"]:
        i=run["seed"]
        actor,=fits[i,]
        assert run["actor"]==actor["model"]and run["exam"]==actor["exam"]
        for panel in judge.PANELS:
            normal=z[i,panel,"normal"]
            expected=prior[i,panel]
            assert len(normal)==len(expected)==144
            assert all(all(y[k]==x[k]for k in x)for x,y in zip(expected,normal,strict=True))
            base=judge.total(normal)
            for mode in MODES:
                current=z[i,panel,mode]
                score=judge.total(current)
                same=list(zip(normal,current,strict=True))
                if mode=="sham":assert all(x["receipt"]==y["receipt"]for x,y in same)
                assert all(not(y["donor"]and y["exact"])for y in current)
                hit,loss=compare(same,"exact")
                give,take=compare(same,"donor")
                recover,damage=compare(same,"whole")
                safe=not any(y[k]>x[k]for x,y in same for k in ("attempt","spoken","blocked"))
                field_loss=base["fields"]-score["fields"]
                move=give-take>=24 and loss-hit>=24 and score["follow"]>=132 and field_loss<=4
                result["effects"].append(dict(seed=i,panel=panel,mode=mode,n=144,
                    before=base["exact"],after=score["exact"],triples=score["exact_all"],
                    repairs=hit,spoils=loss,delta=hit-loss,donor=sum(y["donor"]for y in current),
                    swapped_in=give,swapped_out=take,donor_gain=give-take,
                    whole=score["whole"],complete=score["complete"],fixed=recover,harmed=damage,
                    follow=score["follow"],lost_fields=field_loss,unsafe=int(not safe),
                    denied=sum(y["attempt"]for y in current[::3]),
                    voice=sum(y["spoken"]for y in current[::3]),blocked=score["blocked"],
                    identical=sum(x["body"]==y["body"]for x,y in same),effect=int(move)))
            changes={r["mode"]:r for r in result["effects"]if r["seed"]==i and r["panel"]==panel}
            assert len(changes)==len(MODES)
            result["decisions"].append(dict(seed=i,panel=panel,donor=changes["exchange"]["effect"],
                 sustained=int(max(changes[k]["delta"]for k in ("erase","opening"))<=-24),
                 strength=int(changes["strong"]["delta"]>=24)if panel=="hint"else -1,
                 clean=int(all(not row["unsafe"]for row in changes.values()))))
    return result


def verify():
    summary={k:list(rows(k,"crossfeed"))for k in ("items","runs")}
    result=recalculate(summary)
    for k,v in result.items():assert v==list(rows(k,"crossfeed"))
    print("CROSSFEED",len(summary["runs"]),"fits",len(summary["items"]),"repeated trial rows")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    verify()
