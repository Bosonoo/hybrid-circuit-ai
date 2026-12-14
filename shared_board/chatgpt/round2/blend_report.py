"""QA. Full counts, not scores from selected runs."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from blend_check import PANELS,MODES,BORDERS,B,SALT,CODES
from alias_report import ORDER

FOLDER = HERE/"results"/"QA"


def grade(row):
    out = dict(F=True,B=True,Q=True)
    for k in PANELS:
        x,y = [row[k][mode]["summary"] for mode in MODES]
        before,after = [r["all"]["exact"]/B for r in (x,y)]
        if k[0]=="F":
            out["F"] &= after>=.8 and after-before>=.1
        else:
            out["B"] &= after>=.25 and after-before>=.15
        a,b = [r["hand"]["quiet"]/r["hand"]["n"] for r in (x,y)]
        out["Q"] &= b>=.98 and b-a>=-.01
    return out


def verify(part):
    x = part["summary"]
    assert x["turns"]==x["hand"]["n"]==B*12
    assert len(part["sample"])==2
    assert x["exact"]==sum(x["speech"][k]["exact"] for k in CODES)
    assert x["exact"]<=x["finished"]<=x["turns"]
    assert 0<=x["all"]["sets"]*4<=x["all"]["exact"]<=B
    assert min(r["exact"] for r in x["speech"].values())>=x["all"]["exact"]
    for event in part["sample"]:
        assert [r["turn"] for r in event]==list(CODES)
    for k in CODES:
        assert len(part["bins"][k])==8 and sum(part["bins"][k])==B


def report(export):
    lines = ["QA | Same weights, one change to the picture mixture. R = rounded. Cnt = continuous.",
             "Each row 512 complete exchanges, 128 sets of four. Sentences and quiet /6,144.",
             "Each turn in order /512. "+" ".join(CODES),
             "Run   set mode all sets sentences quiet ink move   turns in order"]
    results = {}
    for name in ORDER:
        f = FOLDER/f"QA_{name}_result.json"
        if export:
            save_json(f,load_json(WORK/f.name),compact=True)
        r = load_json(f)
        prev = load_json(FOLDER.parent/"Q1"/f"Q1_{name}_social_result.json")
        assert r["salt"]==SALT and r["meta"]==prev["meta"] and r["source"]==prev["inputs"]
        assert r["name"]==name and prev["ended"]<=r["started"]<=r["ended"]
        assert len(set(r[k]["inputs"] for k in PANELS))==4
        if name[0]=="C":
            other = r
        else:
            assert r["meta"]["practice"]==other["meta"]["practice"]
            assert all(abs(r["meta"][k]/other["meta"][k]-1.)<.01 for k in ("trainable","total"))
            assert all(r[k]["inputs"]==other[k]["inputs"] for k in PANELS)
        for k in PANELS:
            x = r[k]
            if k in ("F","B"):
                assert x["rounded"]["summary"]=={u:v for u,v in prev[k].items() if u!="control"}
            for mode in MODES:
                verify(x[mode])
                s = x[mode]["summary"]
                h = s["hand"]
                assert max(h["move"],h["ink"])<=h["n"]-h["quiet"]<=h["move"]+h["ink"]
                label = "R" if mode=="rounded" else "Cnt"
                lines.append(f"{name}    {k:2}  {label:3}  {s['all']['exact']:3}  {s['all']['sets']:3}    "
                             f"{s['exact']:4}  {h['quiet']:4} {h['ink']:4} {h['move']:4}   "+
                             " ".join(f"{s['speech'][v]['exact']:3}" for v in CODES))
            if k[0]=="F" and x["rounded"]["summary"]["all"]["exact"]/B>.90:
                lines.append(f"{name} {k} rounded above 90%. Ten points of gain impossible.")
        results[name] = r,grade(r)
    lines += ["","Rounded run's strength before choosing. Bin boundaries "+" ".join(map(str,BORDERS)),
              "Left-inclusive including .5 in upper group. Actual decision uses logit >0."]
    for name,(r,_) in results.items():
        for k in PANELS:
            bins = [sum(col) for col in zip(*r[k]["rounded"]["bins"].values())]
            lines.append(f"{name} {k:2} "+" ".join(f"{n:5}" for n in bins))
    for a in "CG":
        for k in ("F","B","Q"):
            marks = [results[a+i][1][k] for i in "123"]
            guess = a=="C" and k=="F"
            lines.append(f"{a} {k} "+"".join("P" if v else "F" for v in marks)+
                         (" PASS" if all(marks) else " FAIL")+(" RIGHT" if all(marks)==guess else " WRONG"))
    path = FOLDER/"digest.txt"
    content = "\n".join(lines)+"\n"
    if export:
        path.write_text(content,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==content
    print(content)
    return results


if __name__=="__main__":
    report("--export" in sys.argv)
