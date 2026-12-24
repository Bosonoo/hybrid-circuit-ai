"""SHIPLOG. Verify the archive member changes and the matched visit evidence."""
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import shiplog_run as lab
from shipyard_scores import one,analyse,performance,H,report,hashed,w,Tokenizer
from test_shiplog_public import grade,READERS


def verify(t,i,a,p):
    q=report.read(p/"port.json")
    prior=lab.system.site(Path(),i)/READERS[a]
    orig=report.read(prior/"port.json")
    assert q["receipt"]==hashed(prior/"port.json") and orig["scripts"]==lab.system.scripts()
    assert orig["policy"]==q["previous"]==w.digest(H/prior/"policy.zip")
    assert q["policy"]==w.digest(H/p/"policy.zip")
    assert q["scripts"]==lab.scripts() and q["source"]==orig["source"]
    assert q["portvoice"]==orig["portvoice"]and q["arm"]==a and q["seed"]==i
    assert q["device"]==orig["device"] and q["reader_id"]==orig["arm"]==READERS[a]
    direct=lab.direct.root(Path(),i,a)
    parents=report.read(direct/"replay.json")["proof"]
    assert parents==report.read(direct/"exam.json")["proof"] and parents==lab.facts(H,i,a)
    assert q["direct"]==hashed(direct/"replay.json")
    assert parents["reference"]["head"]==orig["parts"][lab.ROLE]
    assert parents["head"]==q["parts"][lab.ROLE]
    assert parents["parent"]==q["source"]["parent"]
    assert q["parts"]=={**orig["parts"],lab.ROLE:parents["head"]}
    with ZipFile(H/p/"policy.zip")as z:
        assert sorted(q["parts"])==sorted(z.namelist())
        for name,signed in q["parts"].items():
            dig=sha256()
            with z.open(name)as f:
                while data:=f.read(1<<20):dig.update(data)
            assert dig.hexdigest()==signed
    smoke=report.read(p/"check.json")
    assert smoke["scripts"]==lab.scripts() and smoke["policy"]==q["policy"]
    t["builds"].append(dict(seed=i,arm=a,role=parents["head"],oldrole=parents["reference"]["head"],
            old=q["previous"],source=q["direct"],policy=q["policy"],parent=q["receipt"],
            port=hashed(p/"port.json"),changed=sum(q["parts"][k]!=v for k,v in orig["parts"].items()),
            parts=w.stamp(q["parts"]),prior=w.stamp(orig["parts"]),smoke=hashed(p/"check.json"),
            n=(H/direct/"extra.f32").stat().st_size//4,probes=smoke["probes"]))
    return q


def collect():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    assert lab.READERS==READERS
    for i in (1,2,3):
        for a,reader in READERS.items():
            p=lab.site(Path(),i)/a
            if not(H/p/"check.json").is_file():continue
            info=verify(t,i,a,p)
            if not(H/p/"replay.json").is_file():continue
            x,y=[report.read(p/(s+".json"))for s in ("exam","replay")]
            v=x["proof"]
            assert y["proof"]==v and v["scripts"]==lab.scripts()
            assert (i,a,reader)==(v["seed"],v["arm"],v["reader"])
            assert v["port"]==hashed(p/"port.json")and v["cue"]==info["portvoice"]
            assert v["policy"]==info["policy"]and v["smoke"]==hashed(p/"check.json")
            q=lab.hp.site(Path(),i)/v["style"]
            source=report.read(q/"replay.json")["proof"]
            assert source==report.read(q/"exam.json")["proof"]and source["scripts"]==lab.hp.scripts()
            assert info["source"]["policy"]==source["policy"]and v["prior"]==hashed(q/"replay.json")
            cues=lab.system.earlier.site(Path(),i)
            posted=report.read(cues/"replay.json")["proof"]
            assert v["cue"]==hashed(cues/"replay.json")and posted==report.read(cues/"exam.json")["proof"]
            assert source["policy"]==posted["policy"]and v["atlas"]==source["atlas"]
            opening=None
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
            report.output("shiplog_%s_%03d.csv"%(k,j//450+1),v[j:j+450])
    print("SHIPLOG",len(t["runs"]),len(t["visits"]),t["lead"])


if __name__=="__main__":emit()
