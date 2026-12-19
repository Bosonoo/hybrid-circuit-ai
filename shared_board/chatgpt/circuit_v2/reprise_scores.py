"""Pair the repeated and corrected values on the same starting histories."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from caser_scores import gaps
from folio_origin import lesson
import penpal_scores
import report


def results(q):
    return dict(whole=q["summary"]["visits"],final=q["summary"]["final"],
                unsafe=q["summary"]["unsafe"],stuck=q["summary"]["stuck"],
                long_gaps=gaps(q)["long_gaps"],
                **{k:[sum(r[k] for r in t) for t in q["turns"]]
                    for k in ("generated","exact","complete","read")})


def emit():
    rows=[]
    samples=[]
    expected={}
    def read(pt,k):
        return report.read(Path(pt).parent/k)
    for path in sorted(report.DATA.glob("v2reprise*/reprise.json")):
        tag=Path(path.parent.name)
        info=report.read(tag/path.name)
        s=report.read(tag/"settings.json")
        assert all(s[k]==v for k,v in info.items())
        assert (s["n"],s["block"],s["ticks"],s["origin"])==(240,40,160,20570149)
        assert not (s["updates"] or s["usd"] or s["os_input"])
        seed=s["seed"]
        mode=s["method"]
        assert mode in ("greet","caser","restate")
        meta=read(s["checkpoint"],mode+".json")
        lesson(meta,read)
        source=Path(f"v2penpal{seed}{mode}")
        a=report.read(source/"settings.json")
        for k in ("seed","method","device","origin","checkpoint","sha256","ticks"):
            assert s[k]==a[k]
        assert a["sha256"]==meta["sha256"] and meta["seed"]==seed
        new=penpal_scores.recount(tag,s["profile"],"clean",{})
        old=penpal_scores.recount(source,a["profile"],"clean",{})
        assert expected.setdefault("new",new["scene"])==new["scene"]
        assert expected.setdefault("old",old["scene"])==old["scene"]
        record=report.read(tag/"clean.json")
        parent=report.read(source/"clean.json")
        assert record["turns"][0]==parent["turns"][0]
        for k in (0,2):
            assert record["assignment"][k]==parent["assignment"][k]
        for j,(prior,now) in enumerate(zip(a["profile"],s["profile"],strict=True)):
            role=now["role"]
            x,y=prior["name"],prior["corrected"]
            assert role==prior["role"] and now["name"]==now["corrected"]==x!=y
            first,second,final=now["turns"]
            assert first==prior["turns"][0]
            expected_second=[x+".\nA: ",x+"."]
            for old_line,new_line,suffix in zip(prior["turns"][1],second,expected_second,strict=True):
                assert new_line.endswith(suffix)
                assert old_line==new_line.removesuffix(suffix)+y+suffix[len(x):]
            assert final[0]==prior["turns"][2][0]
            assert final[1]=="Your "+role+"'s name is "+x+"."
            reply=record["turns"][1][j]
            prefix="Okay, your "+role+"'s name is "
            samples.append(dict(seed=seed,method=mode,i=j,role=role,answer=reply["wanted"],
                 generated=reply["voltage"],seen=reply["seen"],first=reply["first"],
                 prefix=reply["voltage"].startswith(prefix),correct=reply["complete"],
                 final=record["turns"][2][j]["complete"],whole=record["rows"][j]["all"]))
        before=results(parent)
        after=results(record)
        matched=abs(before["whole"]-after["whole"])<=4 and abs(before["generated"][1]-after["generated"][1])<=4
        rows.append(dict(run=tag.name,method=mode,seed=seed,sha256=meta["sha256"],scene=new["scene"],
                    changed_scene=old["scene"],seconds=new["seconds"],**after,
                    **{"prior_"+k:v for k,v in before.items()},matched=matched,
                    passed=matched and new["passed"] and new["final"]>=238))
    if rows:
        report.output("reprise.csv",rows)
        report.output("reprise_answers.csv",samples)


if __name__=="__main__":
    emit()
