"""Verify spelling against withheld camera labels, never apply an input."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collections import defaultdict
import report
from ordered_scores import read


def recount(r):
    by=defaultdict(list)
    for row in r["examples"]:
        by[row["group"]].append(row)
    out={}
    for g,n in (("prior",20),("swatch",100),("continuous",600),("erase",100),("exchange",100)):
        rows=by[g]
        assert [z["i"] for z in rows]==list(range(n))
        s=r["scores"][g]
        correct=[z["issued"]==z["goal"] for z in rows]
        assert s["correct"]==sum(correct) and s["n"]==n
        out[g]=sum(correct)
        if g=="exchange":
            changed=[by["swatch"][i//10*10+(i-1)%10]["goal"] for i in range(n)]
            assert changed==[z["switched"] for z in rows]
            out["followed"]=sum(a==b["issued"] for a,b in zip(changed,rows,strict=True))
            assert out["followed"]==s["exchanged"]
        if g=="swatch":
            out.update(red_yellow=correct[3],red_black=correct[8],red_yellow_text=rows[3]["issued"],
                       red_black_text=rows[8]["issued"])
            assert "darker" in rows[3]["goal"] and "lighter" in rows[8]["goal"]
        if g in ("swatch","continuous"):
            for token in ("darker","lighter","About"):
                ix=[j for j,z in enumerate(rows) if token in z["goal"]]
                total=sum(correct[j] for j in ix)
                assert s[token.lower()]==[total,len(ix)]
                out[g+"_"+token.lower()]=total
                out[g+"_"+token.lower()+"_n"]=len(ix)
    passed=(out["prior"]==20 and out["swatch"]>=95 and out["red_yellow"] and
            out["red_black"] and out["continuous"]>=540 and
            out["swatch"]-out["erase"]>=20 and out["followed"]>=95)
    assert bool(passed)==r["passed"]
    return dict(**out,drop=out["swatch"]-out["erase"],passed=passed)


def results(prefix):
    fits=[]
    replay=[]
    batches=defaultdict(set)
    counts=defaultdict(dict)
    for f in sorted(report.DATA.glob(prefix+"*/comparison.json")):
        r=read(f)
        p=read(f.parent/"settings.json")
        assert p["digest"]==r["digest"] and r["steps"]==r["last"]==1000 and r["first"]==1
        assert not (r["os_input"] or r["usd"] or r["verify"])
        parent=read((report.DATA/r["parent"]).with_name("open.json"))
        assert parent["sha256"]==r["source"] and r["seed"]==parent["seed"]
        meta=report.subset(r,"seed method parameters checkpoint sha256 parent source practice "
                             "digest first last steps seconds first_loss last_loss max_grad")
        fits.append(dict(**meta,**recount(r)))
        batches[r["seed"]].add(r["practice"])
        counts[r["seed"]][r["method"]]=r["parameters"]
    for f in sorted(report.DATA.glob(prefix+"*/replay.json")):
        r=read(f)
        assert r["verify"] and r["steps"]==10 and r["first"]==101 and r["last"]==110
        assert not (r["os_input"] or r["usd"])
        original=read((report.DATA/r["resume"]).with_name("settings.json"))
        assert r["digest"]==original["digest"] and r["practice"]==original["practice"]
        replay.append(report.subset(r,"seed method resume checkpoint digest practice sha256 "
                                     "reference first last delta identical seconds"))
    assert all(len(keys)==1 for keys in batches.values())
    for sizes in counts.values():
        for v in sizes.values():
            assert abs(v/min(sizes.values())-1)<.01
    return fits,replay


def placements():
    found=[]
    for f in sorted(report.DATA.glob("v2compare[123]/compare.json")):
        m=read(f)
        base=read((report.DATA/m["checkpoint_parent"]).with_name("open.json"))
        fit=read((report.DATA/m["voice"]).with_name("comparison.json"))
        assert fit["method"]=="inherit" and fit["passed"] and fit["sha256"]==m["voice_sha256"]
        assert m["verified"] and m["source"]==base["sha256"]==fit["source"]
        assert m["seed"]==base["seed"]==fit["seed"] and m["neutral"]==0.
        assert all(x.startswith("voice.") for x in m["changed"])
        assert m["dimensions"]["state"]==base["dimensions"]["state"]
        assert m["dimensions"]["additions"]-base["dimensions"]["additions"]==1280
        assert not (m["os_input"] or m["usd"] or m["steps"])
        assert m["scores"]["guard"]["n"]==1024 and m["scores"]["unseen"]["n"]==10
        assert m["accept"]==all(z["passed"] for z in m["scores"].values())
        for k,v in m["scores"].items():
            q=k in ("unseen","practice")
            assert v["passed"]==(v["correct"]==v["n"] and not v["raised"] and
                                  (q or not v["displaced"]))
            found.append(dict(**report.subset(m,"seed checkpoint sha256 source voice voice_sha256 neutral "
                                                "contact accept"),rank=m["lesson"]["rank"],test=k,**v))
    return found


def emit():
    a,b=results("v2compare")
    for name,rows in (("comparison",a),("comparison_restart",b),("comparison_scope",placements())):
        if rows:
            report.output(name+".csv",rows)


if __name__=="__main__":
    emit()
