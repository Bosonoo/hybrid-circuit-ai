"""TH. Recalculate follow-up marks from small per-example records."""
from pathlib import Path
import argparse
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from joint_report import pct
from project_report import ORDER

EXPECTED = {"I1R":{a:dict(S=a=="C",V=a=="C",M=False) for a in "CG"},
            "H1R":{a:dict(P=True,S=False,V=False,M=False) for a in "CG"},
            "Q1":{a:dict(S=False,V=False,M=False,R=False) for a in "CG"}}
CASES = 654
DIGEST = "14191846fd1391f3b2d3901015dfcbed"


def summarize(item,pair):
    n = item["n"]
    assert n==(CASES if pair else 234)
    def col(k):
        assert len(item[k])==n and set(item[k])<=set("01")
        return np.fromiter(map(int,item[k]),dtype=bool)
    named,exact,end = (col(k) for k in ("topic","exact","done"))
    assert not (exact&~end).any()
    result = dict(n=n,topic=int(named.sum()),done=int(end.sum()),exact=int(exact.sum()))
    if pair:
        wrong = col("other")
        right = named&~wrong&end
        other = wrong&~named&end
        together = right[:n//2]&right[n//2:]
        g = n//6
        result.update(right=int(right.sum()),donor=int(other.sum()),pairs=int(together.sum()),
                      uniform=int(together.reshape(3,g).all(0).sum()),double=int((named&wrong).sum()))
    return result


def count(z,kind):
    return {k:summarize(v,kind=="paired") for k,v in z[kind]["events"].items()}


def grade(z,base):
    a = count(z,"paired")
    v = a["live"]
    good = pct(v,"right")
    normal = 2*pct(v,"pairs")
    passed = dict(S=good>=65 and normal>=45)
    for tag,big,small in [("V","voltage","matrix"),("M","matrix","voltage")]:
        passed[tag] = (passed["S"] and pct(a[big],"donor")>=60 and good-pct(a[big],"right")>=40
                       and good-pct(a[small],"right")<=10)
    if z["source"]=="H1R":
        passed["P"] = all(z[k]["events"]["live_remove"]==base[k]["events"]["live"]
                          for k in ("old","paired"))
    if z["source"]=="Q1":
        original = lambda t:pct(count(t,"old")["live"],"topic")
        goal = 2*pct(count(base,"paired")["live"],"pairs")
        passed["R"] = original(base)-original(z)<=3 and goal-normal<=5
    return passed


def report(export=False,partial=False):
    tags = ["I1R","H1R"]+([] if partial else ["Q1"])
    where = HERE/("checks/THb" if partial else "results/TH")
    data = {}
    lines = ["TH | Which signals carry an ordinary follow-up?",
             "Old T1 /234. Matched topics /654. 109 subject pairs in three new wordings = 327 pairs.",
             "Right and donor require finishing, saying the subject and excluding the alternative.",
             "All3 /109 requires both subjects in all three wordings. Removed = no new speech contribution.",
             "On an unchanged state donor means the wrong partner. Exact means exact reference.",
             "Amount is the average share of the final speech input from the association.",
             "Run   ID    State                 T1 exact end   topic right donor pairs all3 exact end  amount>=.5"]
    for tag in tags:
        group = {}
        for name in ORDER:
            stem = f"TH_{tag}_{name}"
            def take(suffix):
                file = where/(stem+"_"+suffix+".json")
                if export:
                    save_json(file,load_json(WORK/file.name))
                return load_json(file)
            r = take("result")
            ex = take("examples")
            parent = load_json(HERE/"results"/tag/f"{tag}_{name}_language_result.json")
            assert r["meta"]==parent["meta"] and r["source"]==tag and r["name"]==name
            assert r["salt"]==216045 and r["started"]<=r["ended"]
            assert r["paired"]["inputs"]==DIGEST
            if not partial and tag!="Q1":
                for label in ("result","examples"):
                    assert take(label)==load_json(HERE/"checks"/"THb"/f"{stem}_{label}.json")
            if name.startswith("G"):
                other = group["C"+name[1]][0]
                assert r["meta"]["practice"]==other["meta"]["practice"]
                assert all(abs(r["meta"][key]/other["meta"][key]-1.)<.01 for key in ("trainable","total"))
            if tag!="I1R":
                first = data["I1R"][name][0]
                assert first["old"]["inputs"]==r["old"]["inputs"]
            else:
                first = r
            for panel in ("old","paired"):
                sample = ex[panel]
                ii = (0,CASES//2,1,CASES//2+1) if panel=="paired" else range(4)
                for i,x in zip(ii,sample):
                    for mode,o in x["outputs"].items():
                        assert o[1]==bool(int(r[panel]["events"][mode]["done"][i]))
                        assert (o[0]==x["reference"] and o[1])==bool(int(r[panel]["events"][mode]["exact"][i]))
            old = count(r,"old")
            assert abs(pct(old["live"],"topic")-parent["speech"]["chat"]["T1"])<1.e-8
            for condition,v in count(r,"paired").items():
                a = old.get(condition)
                lead = " "*13 if a is None else " ".join(f"{a[k]:4}" for k in ("topic","exact","done"))
                key = condition.replace("_remove","")
                gate = r["paired"]["signals"].get(key)
                tail = "" if not gate or "_remove" in condition else f"{gate['mean']:.3f} {gate['high']:4}"
                fields = ("topic","right","donor","pairs","uniform","exact","done")
                lines.append((f"{tag:4} {name}    {condition:18}  "+lead+"   "+
                              " ".join(f"{v[x]:4}" for x in fields)+" "+tail).rstrip())
            group[name] = (r,grade(r,first))
        data[tag] = group
        for arm,pred in EXPECTED[tag].items():
            for k,expected in pred.items():
                marks = [group[arm+s][1][k] for s in "123"]
                lines.append(f"{tag} {arm} {k}  "+"".join("P" if b else "F" for b in marks)+
                             ("  PASS" if all(marks) else "  FAIL")+
                             ("  RIGHT" if expected==all(marks) else "  WRONG"))
    path = where/"digest.txt"
    content = "\n".join(lines)+"\n"
    if export:
        path.write_text(content,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==content
    print(content)
    return data


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    ap.add_argument("--partial",action="store_true")
    arg = ap.parse_args()
    if not arg.export and not arg.partial:
        report(False,True)
    report(arg.export,arg.partial)
