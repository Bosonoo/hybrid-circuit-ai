"""SHIPYARD. Return aggregate metrics, hashes and synthetic action counts only."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import shipyard_run as lab
from homeport_scores import analyse,performance,H,report,hashed,w,Tokenizer
from test_shipyard_public import grade,READERS,STEPS


def one(t,spec,state,file,plan,tok,openings=None):
    i,a=spec["seed"],spec["arm"]
    name=file.stem
    assert state["controls"]=={}
    history=state["visits"]
    probe=state["probes"]
    alt=state["comparisons"]
    par=-1
    view=""
    if openings is not None:
        q=lab.system.site(Path(),i)/READERS[a]/file.name
        certified=report.read(q)
        assert hashed(q)==openings["cases"][name]
        assert certified["layout"]==state["layout"]
        prior=certified["cases"]["0"]
        assert prior["row"]==history[0]
        par=1
        view=prior["screen"]
    analyse(t,spec,state,file,plan,tok)
    items=dict(zip(STEPS,history))
    items.update(probe)
    turns={z["branch"]:z for z in t["turns"][-len(items):]}
    assert set(turns)==set(items)
    for k,q in items.items():
        t["signals"].append(dict(**spec,branch=k,first=par if k=="job"else -1,screen=view if k=="job"else"",
          recovered=int(bool(q["dropped"]and turns[k]["sent"]and not q["missing"])),
          **{j:q[j]for j in ("elapsed","dropped","missing","retries","doubled","waiting","tested","agreed",
                             "took","seek","motion","pressed","actions","backup_count")}))
    assert set(alt)==({"hidden","bypass"}if "return"in probe else set())
    if alt:
        assert probe["return"]["full"]==alt["bypass"]["full"]
        assert probe["return"]["target"]==alt["hidden"]["target"]==alt["bypass"]["target"]
        assert not alt["bypass"]["took"]
        story=history[2]["sent"]
        for test,q in [("return",probe["return"]),*sorted(alt.items())]:
            checked=performance(tok,plan,dict(through=history[:3]+[q],held=0),{})[-1]
            assert q["size"]>=0 and q["size"]<=224
            known=int(bool(story and q["chart"]==w.stamp(story[:224]) and q["size"]==len(story[:224])))
            t["checks"].append(dict(**spec,branch=test,source=state["save"]["art"]["state"],
                delivered=w.stamp(q["sent"]),story=known,history=w.stamp(q["flips"]),
                prior=sum(f[1]==53 for f in q["flips"]),correct=checked["passed"],delivery=checked["delivery"],
                issued=w.stamp(q["issued"]),**{k:q[k]for k in ("full","target","heard","actions","elapsed","tested",
                  "agreed","took","seek","visible","typed","held","fields","chart","size","submitted","dropped",
                  "missing","attempts","pressed","applied","backup_count","blocked","waiting","doubled")}))
    return int(par==1)


def collect():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    assert lab.READERS==READERS
    for i in (1,2,3):
        for a,reader in READERS.items():
            p=lab.site(Path(),i)/a
            if not(H/p/"replay.json").is_file():continue
            x,y=[report.read(p/(s+".json"))for s in ("exam","replay")]
            v=x["proof"]
            assert y["proof"]==v and v["scripts"]==lab.scripts()
            assert (i,a,reader)==(v["seed"],v["arm"],v["reader"])
            gate=lab.system.site(Path(),i)/reader
            info=report.read(gate/"port.json")
            assert v["port"]==hashed(gate/"port.json")and v["cue"]==info["portvoice"]
            assert v["policy"]==info["policy"]==w.digest(H/gate/"policy.zip")
            assert info["scripts"]==lab.system.scripts()and info["arm"]==reader
            q=lab.hp.site(Path(),i)/v["style"]
            source=report.read(q/"replay.json")["proof"]
            assert source==report.read(q/"exam.json")["proof"]and source["scripts"]==lab.hp.scripts()
            assert info["source"]["policy"]==source["policy"]and v["prior"]==hashed(q/"replay.json")
            cues=lab.system.earlier.site(Path(),i)
            posted=report.read(cues/"replay.json")["proof"]
            assert v["cue"]==hashed(cues/"replay.json")and posted==report.read(cues/"exam.json")["proof"]
            assert source["policy"]==posted["policy"]and v["atlas"]==source["atlas"]
            opening=None
            if a!="returning"and (H/gate/"replay.json").is_file():
                opening=report.read(gate/"replay.json")["proof"]
                assert opening==report.read(gate/"exam.json")["proof"]
                assert opening["scripts"]==lab.opening.scripts()and opening["policy"]==v["policy"]
            parity=0
            for form in lab.cases.PANELS:
                for j,plan in enumerate(lab.cases.cases(form)):
                    key=form+"_%02d"%j
                    file=p/(key+".json")
                    val=report.read(file)
                    assert v["cases"][key]==hashed(file)
                    orig=report.read(q/file.name)
                    assert val["previous"]==source["cases"][key]==hashed(q/file.name)
                    assert val["layout"]==orig["layout"]and val["requests"]==orig["requests"]
                    assert val["visits"][0]["before"]==orig["visits"][0]["before"]
                    assert val["visits"][0]["decision"]==posted["examples"][key]["0"]["volts"][reader]
                    parity+=one(t,dict(seed=i,arm=a,panel=form,case=j),val,file,plan,tok,opening)
            t["runs"].append(dict(seed=i,arm=a,reader=reader,style=v["style"],policy=v["policy"],
                 inherited=source["policy"],prior=v["prior"],port=v["port"],cue=v["cue"],
                 scripts=w.stamp(v["scripts"]),parity=parity,
                 exam=hashed(p/"exam.json"),replay=hashed(p/"replay.json"),
                 ticks=v["ticks"],seconds=x["seconds"],again=y["seconds"]))
    grade(t)
    return t


def emit():
    t=collect()
    for k,v in t.items():
        for j in range(0,len(v),450):
            report.output("shipyard_%s_%03d.csv"%(k,j//450+1),v[j:j+450])
    print("SHIPYARD",len(t["runs"]),len(t["visits"]),t["lead"])


if __name__=="__main__":emit()
