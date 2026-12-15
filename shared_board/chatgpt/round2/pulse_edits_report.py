"""PWE. Count every changed answer as well as the untouched third fact."""
from pathlib import Path
import argparse
import re
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_edits import material,Codec,MODES,GROUPS,PANELS,FACTORY,NAMES,QUESTIONS
from world_report import validate_answers
from lessons import HERE,WORK,save_json,load_json

COUNT = 4*GROUPS
SHOW = ("dog","cat","words","draw","visit","group")
SWAPS = ("opposite","links","cells")


def totals(hit):
    assert hit.shape==(COUNT,4) and hit.dtype==bool
    q = [*hit.sum(0),hit.all(1).sum(),hit.reshape(GROUPS,16).all(1).sum()]
    return dict(zip(SHOW,map(int,q),strict=True))


def measure(c,row,b,n):
    assert row["inputs"]==b["inputs"] and set(row["answers"])==set(MODES)
    assert len(row["states"])==COUNT//48
    assert all(re.fullmatch("[a-f0-9]{32}",x) for x in row["states"])
    y = np.array(b["y"],dtype=object).reshape(-1,4)
    swap = np.arange(COUNT)^3
    other = y[swap]
    assert np.array_equal((y==other).sum(0),[0,COUNT,0,0])
    responses = {}
    for key in MODES:
        values = validate_answers(row["answers"][key],c,COUNT*4)
        responses[key] = np.array(values,dtype=object).reshape(-1,4)
    assert np.array_equal(responses["full"][swap],responses["opposite"])
    if n[0] in "FG":
        for j,k in (("links","full"),("cells","opposite"),("linkedit","opposite"),("celledit","edit")):
            assert np.array_equal(responses[j],responses[k])
    q = {mode:totals(out==y) for mode,out in responses.items()}
    q.update({k+"-donor":totals(responses[k]==other) for k in SWAPS})
    assert q["opposite-donor"]==q["full"]
    return q,responses


def grade(r,n,data):
    def hit(k,percent):
        return r[k]["visit"]*100>=percent*COUNT
    def gain(a,b,pp):
        return (r[a]["visit"]-r[b]["visit"])*100>=pp*COUNT
    t = hit("full",70) and r["full"]["group"]*100>=45*GROUPS
    e = (t and hit("edit",55) and r["edit"]["group"]*100>=25*GROUPS
         and all(gain("edit",k,20) for k in ("add","average")))
    marks = dict(T=t,E=e)
    if n[0] in "CP":
        for key,a,b in (("M","links","cells"),("V","cells","links")):
            marks[key] = (t and hit(a+"-donor",60) and gain(a+"-donor",a,40)
                          and gain(a+"-donor",b+"-donor",25))
        marks["L"] = (e and hit("linkedit",50) and gain("linkedit","edit",-10)
                      and gain("linkedit","celledit",25))
    marks["H"] = (e and all((r["edit"]["visit"]-z["edit"]["visit"])*100>=10*COUNT
                            for k,z in data.items() if k[0]!=n[0] and k[1]==n[1]))
    return marks


def report(export=False,tag="PW1"):
    folder = HERE/"results"/"PWE"
    lines = ["PWE | "+tag+" | Answering four questions independently after 24 messages.",
             "Each row counts dog cat picture-description drawing and visit out of 768.",
             "Group is all 16 answers out of 192 groups.",
             "Suffix -donor scores against the changed dog and drawing, same cat.",
             "All other rows score against original truth. Edit never receives the original state.",
             "A last edits near. B same edits early. U near with unfamiliar pictures.",
             "Name Panel Action        dog  cat words draw visit group"]
    c = Codec()
    records = {p:{} for p in PANELS}
    examples = []
    for s in "123":
        books = material(c,int(s))
        for arm in "CFGP":
            n = arm+s
            assert n in NAMES
            fn = f"PWE_{tag}_{n}_result.json"
            data = load_json((WORK if export else folder)/fn)
            assert data["meta"]==load_json(HERE/"results"/tag/f"{tag}_{n}_result.json")["model"]
            assert set(data["panels"])==set(PANELS)
            for k,b in books.items():
                q,z = measure(c,data["panels"][k],b,n)
                records[k][n] = q
                for mode,row in q.items():
                    lines.append(n+" "+k+" "+mode.ljust(16)+" ".join(f"{row[j]:4d}" for j in SHOW))
                if s=="1":
                    if arm=="C":
                        examples.append(k+" first group's first context and three variants")
                        cases = b["example"]
                        for j,txt in enumerate(cases[0][0]):
                            examples.append(str(j+1)+" "+repr(list(dict.fromkeys(h[j] for h,t in cases))))
                        examples.append("questions "+repr(QUESTIONS))
                        for i,(_,target) in enumerate(cases):
                            examples.append("world "+str(i)+" target "+repr(target))
                    for mode in ("full","links","cells","edit","linkedit","average","add"):
                        examples.append(n+" "+k+" world 0 "+mode+" "+repr(z[mode][0].tolist()))
            if export:
                save_json(folder/fn,data,compact=True)
    lines.extend(["","All marks are per family and panel. No scoring only the stories that already worked."])
    for p,group in records.items():
        for arm in "CFGP":
            marks = [grade(group[arm+s],arm+s,group) for s in "123"]
            predicted = {"T","M"} if p=="A" and arm=="C" else set()
            for i,row in enumerate(marks,1):
                lines.append(p+" "+arm+str(i)+" "+" ".join(k+("+" if val else "-") for k,val in row.items()))
            yes = [k for k in marks[0] if all(d[k] for d in marks)]
            wrong = [k for k in marks[0] if (k in yes)!=(k in predicted)]
            lines.append(p+" "+arm+" pass "+(" ".join(yes) or "none")+"  wrong "+(" ".join(wrong) or "none"))
    stem = "digest" if tag=="PW1" else "second"
    for name,body in ((stem,lines),(stem+"_examples",examples)):
        content = "\n".join(body)+"\n"
        path = folder/(name+".txt")
        if export:
            path.write_text(content,encoding="utf-8",newline="\n")
        assert path.read_text(encoding="utf-8")==content
    print("\n".join(lines))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source",choices=tuple(FACTORY),default="PW1")
    p.add_argument("--export",action="store_true")
    a = p.parse_args()
    report(a.export,a.source)
    if not a.export and a.source=="PW1" and (HERE/"results"/"PWE"/"second.txt").exists():
        report(False,"PW1R")
