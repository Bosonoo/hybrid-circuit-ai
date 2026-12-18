"""Recount spelling contacts and unassisted answers without model execution."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def emit():
    visits=[]
    panels=[]
    answers=[]
    spelling=[]
    for p in sorted(report.DATA.glob("v2letter*/letter.json")):
        d=report.read(p.relative_to(report.DATA))
        cases=report.read(Path(p.parent.name)/"replies.json")
        assert len(cases)==d["n"] and len(set(x["name"] for x in cases))==len(cases)
        assert not d["os_input"] and not d["usd"] and d["updates"]==0
        for item in cases:
            a,b,c=item["name"]
            key=d["upper"].index(a)+2*d["lower"].index(b)+d["lower"].index(c)
            assert item["held"]==(key%4==0)
        test=[x for x in cases if x["held"]]
        assert len(test)==d["held"]==d["n"]-d["train"]
        prefix=dict(run=p.parent.name,**report.subset(d,"seed checkpoint sha256"))
        for tag in ("own","own_immediate","own_late","forced_immediate","forced_late"):
            assert d["rates"][tag]==sum(x[tag]==x["reply" if tag=="own" else "wanted"] for x in test)
        visits.append(dict(**prefix,**report.subset(d,"n train held ridge upper lower seconds"),**d["rates"]))
        answers.extend(dict(**prefix,**x) for x in test)
        assert len(d["panels"])==21
        for row in d["panels"]:
            given=row["predictions"]
            permutation=row["rotation"]
            assert sorted(permutation)==list(range(len(test))) and all(i!=k for i,k in enumerate(permutation))
            positions=[sum(a[i]==b["name"][i] for a,b in zip(given,test,strict=True)) for i in range(3)]
            assert positions==row["positions"] and row["n"]==len(test)
            assert sum(g==v["name"] for g,v in zip(given,test,strict=True))==row["exact"]
            assert sum(given[j]==v["name"] for j,v in zip(permutation,test,strict=True))==row["shuffled"]
            lead=d["rates"]["forced_late" if row["moment"].startswith("forced") else "own_late"]
            assert row["lead"]==(row["exact"]>=.9*len(test) and row["shuffled"]<=.05*len(test)
                                    and row["exact"]-lead>=.2*len(test))
            panels.append(dict(**prefix,**report.subset(row,
                "moment contact width train n exact shuffled collisions energy lead"),
                first=positions[0],middle=positions[1],end=positions[2]))
            spelling.extend(dict(seed=d["seed"],moment=row["moment"],contact=row["contact"],
                        name=x["name"],decoded=value,other=given[j]) for x,value,j in
                        zip(test,given,permutation,strict=True))
    for f,cases in (("letter_answers",answers),("letter_readings",spelling),
                    ("letter_panels",panels),("letter_visits",visits)):
        if cases:
            report.output(f+".csv",cases)


if __name__=="__main__":
    emit()
