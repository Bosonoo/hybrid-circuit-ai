"""TEMPER. Check pre/fit restarts, both fresh exams and the CALICOR reference rows."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study_yielding import Volume
from temper import MODES,area,install
from test_temper_public import pilot,compare,table


def emit(src,out):
    home = area(src,Volume(out))
    u,rc = install()
    import calicor_scores as grade
    assert grade.study is rc
    w = u.w
    data = defaultdict(list)
    for a in MODES:
        loc = u.site(home,1,a)/"timing.json"
        if not loc.is_file():
            break
        test = w.read(loc)
        plan = w.read(u.d.root(home,1)/"plan.json")
        assert test["spec"] == u.config(home,1,a,plan,test["spec"]["plain"]["fixed"])
        assert test["spec"]["plain"]==w.read(u.d.root(home,1)/"plain"/"fit.json")["spec"]
        assert test["steps"]==len(test["history"])==len(test["durations"]) and test["total"]==sum(test["durations"])
        assert [q["step"] for q in test["history"]]==list(range(1,201))
        keys = ("total","gradient","peak","maximum","steps","final","elapsed","cold")
        data["pilot"].append(dict(seed=1,arm=a,plan=w.stamp(plan),parent=w.PARENTS[0],
                                  file=w.digest(loc),spec=w.stamp(test["spec"]),**{k:test[k] for k in keys}))
    if data["pilot"]:
        grade.report.output("temper_pilot_001.csv",data["pilot"])
        print([(r["arm"],r["total"],r["gradient"],r["peak"]) for r in data["pilot"]])
    pilot(data.pop("pilot"))
    tok = rc.Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    ids = rc.r.b.encoder(home)
    for i in (1,2,3):
        for a in rc.ARMS:
            if (u.site(home,i,a)/"repeat.json").exists():
                grade.collect(home,data,i,a,tok,ids)
    if not data["runs"]:
        return
    tested = {v["seed"] for v in data["runs"]}
    data["reference"] = [r for r in table("calicor","runs") if r["seed"] in tested and r["arm"] in ("parent","full")]
    assert {(v["seed"],v["arm"]) for v in data["reference"]}=={(i,a) for i in tested for a in ("parent","full")}
    compare(data)
    for name,records in data.items():
        for j in range(0,len(records),2000):
            grade.report.output(f"temper_{name}_{1+j//2000:03d}.csv",records[j:j+2000])
    print([(r["seed"],r["arm"],r["named"],r["sets"],r["formed_cause"]) for r in data["summary"]])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit(*map(Path,sys.argv[1:3]))
