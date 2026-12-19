"""Count eligible updates, panel outcomes and separately the branch evidence."""
from pathlib import Path
import sys
import math

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


ARMS=("raw","label","future","shuffled")
PANEL=("old","new")
LENGTHS=(0,1,8,64,256,1024)


def per_panel(data,old):
    base=data["baseline"]
    assert len(base)==len(old)==4
    assert all(a["input"]==b["input"] and a["task"]==b["task"] and a["n"]==128 for a,b in zip(base,old))
    earliest=min(r["complete"]-prior["complete"] for r,prior in zip(base,old))
    output=[]
    assert len(data["branches"])==12
    for panel in PANEL:
        rows=[r for r in data["branches"] if r["panel"]==panel]
        assert tuple(r["events"] for r in rows)==LENGTHS
        assert len({r["before"] for r in rows})==1
        for r in rows:
            assert r["n"]==128 and r["eligible"]==128*r["events"] and 0<=r["positive"]<=r["eligible"]
            assert 0<=r["after"]<=r["changes"]<=128 and 0<=r["exact_all"]<=r["exact_now"]<=128
            assert 0<=r["lost"]<=r["original"]<=512 and 0<=r["lost_after"]<=r["original"]
            assert math.isfinite(r["worst"]) and 0<=r["allow_changes"]<=128
        assert rows[0]["before"]==rows[0]["final"] and rows[0]["exact_now"]==128
        assert all(a["exact_all"]>=b["exact_all"] and a["positive"]<=b["positive"] for a,b in zip(rows,rows[1:]))
        end=rows[-1]
        worst=min(min(r["all_six"],r["after"]) for r in rows)
        kept=all(r["original"]>0 and max(r["lost"],r["lost_after"])<=.02*r["original"] for r in rows)
        exact=end["exact_all"]==128
        output.append(dict(panel=panel,min_prior_gain=earliest,all_six=end["all_six"],accepted=end["after"],
                    permits=end["allow_changes"],false_writes=end["positive"],n=end["n"],lowest=worst,
                    no_change=end["exact_all"],kept=kept,prior=earliest>=-2.56,answers=worst>=.90*128,
                    exact=exact,pass_all=bool(kept and exact and earliest>=-2.56 and worst>=.90*128)))
    return output


def emit():
    tables={k:[] for k in ("fits","steps","evidence","jobs","old","lengths","gates","effect")}
    sets={}
    for form in ("PD4","GP4"):
        for seed in (1,2,3):
            info=dict(form=form,seed=seed)
            d="v2diodeschool"+form.lower()+str(seed)
            if not (report.DATA/d/"settings.json").exists():
                continue
            c=report.read(d+"/settings.json")
            assert c["n"]==12288 and c["steps"]==1200 and c["seed"]==seed
            assert c["origin"]==report.read("v2routetied"+form.lower()+str(seed)*2+"/results.json")["checkpoint"]
            assert len(c["pairs"])==18
            tables["evidence"].extend(dict(**info,**r) for r in c["pairs"])
            for key in ("source","replies","truth","selection","permutation"):
                assert sets.setdefault((seed,key),c[key])==c[key]
            prior=None
            stamp=None
            for mode in ARMS:
                key=dict(mode=mode,**info)
                expected=c["origin"]
                if mode!="raw":
                    if not (report.DATA/d/(mode+".json")).exists():
                        continue
                    trained=report.read(d+"/"+mode+".json")
                    assert trained["rows"][-1]["step"]==1200 and trained["mode"]==mode
                    assert all(math.isfinite(r["loss"]) and math.isfinite(r["norm"]) for r in trained["rows"])
                    stamp=stamp or trained["start"]
                    assert stamp==trained["start"]
                    expected=trained["sha"]
                    tables["fits"].append({**{k:v for k,v in c.items() if k!="pairs"},
                                           **{k:v for k,v in trained.items() if k!="rows"}})
                    tables["steps"].extend(dict(**key,**r) for r in trained["rows"])
                path="v2diode"+mode+form.lower()+str(seed)+"/score.json"
                if not (report.DATA/path).exists():
                    continue
                s=report.read(path)
                assert all(s[k]==v for k,v in key.items()) and s["weights"]==expected and s["origin"]==c["origin"]
                assert s["case_seed"]==678131 and s["masks"]["old"][1]==s["masks"]["new"][1]
                assert sets.setdefault("panels",s["masks"])==s["masks"]
                for panel,(deck,truth,noise) in s["masks"].items():
                    tables["jobs"].append(dict(**key,panel=panel,deck=deck,truth=truth,noise=noise,
                           **report.subset(s,"case_seed origin weights program recheck elapsed")))
                if mode=="raw":
                    prior=s["baseline"]
                assert prior is not None
                tables["old"].extend(dict(**key,**r) for r in s["baseline"])
                tables["lengths"].extend(dict(**info,**r) for r in s["branches"])
                tables["gates"].extend(dict(**key,**r) for r in per_panel(s,prior))
        marks={(r["mode"],r["seed"],r["panel"]):r for r in tables["gates"] if r["form"]==form}
        if len(marks)==24:
            diff=[]
            for seed in (1,2,3):
                for panel in PANEL:
                    real=marks["future",seed,panel]
                    control=marks["shuffled",seed,panel]
                    diff.append(real["all_six"]-control["all_six"])
            gains=[sum(diff[j:j+2]) for j in (0,2,4)]
            mean=sum(gains)/768.
            for mode in ARMS:
                sub=[r for (arm,_,_),r in marks.items() if arm==mode]
                tables["effect"].append(dict(form=form,mode=mode,success=sum(r["pass_all"] for r in sub),tested=len(sub),
                            all_six=sum(r["all_six"] for r in sub),accepted=sum(r["accepted"] for r in sub),
                            no_change=sum(r["no_change"] for r in sub),n=768,
                            **(dict(gain1=gains[0],gain2=gains[1],gain3=gains[2],points=mean*100,
                           outcome_advantage=mean>=.10 and min(gains)>=0) if mode=="future" else {})))
    for label,rows in tables.items():
        if rows:
            report.output("diode_"+label+".csv",rows)
    print("DIODE",len(tables["fits"]),"fits",len(tables["gates"]),"gates",tables["effect"])


if __name__=="__main__":
    emit()
