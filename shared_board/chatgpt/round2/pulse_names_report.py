"""PWN. Paired early and late name questions with all failure types."""
from collections import Counter
from pathlib import Path
import argparse
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_names import (cases,Codec,right,world,COUNT,ORDER,ALL,REPEAT,TEST,FACTORY,NAMES)
from world_report import validate_answers
from lessons import HERE,WORK,save_json,load_json

MODES = tuple(ALL)+tuple(k+suffix for k in REPEAT for suffix in TEST)
WORDS = {item:{right(item,name):name for name in world.tw.NAMES} for item in ORDER}
ERRORS = ("right","other","refuse","stale","invent","rest")


def classify(q,k,idx,a,phrase,gold):
    if phrase==gold:
        return "right"
    if phrase==world.IDK+"\n":
        return "refuse"
    h = k[0]
    old_first,old_second,correct,new_first = q["names"][idx]
    pets = (q["first"],q["other"])
    active = (new_first if h=="R" else old_first,correct if h=="C" else old_second if h in "PJR" else None)
    value = WORDS[pets[a]].get(phrase)
    if value is None:
        return "rest"
    if value==active[1-a]:
        return "other"
    if (a==0 and h=="R" and value==old_first) or (a==1 and h=="C" and value==old_second):
        return "stale"
    return "invent"


def compare(c,book,x,n,lines):
    assert x["inputs"]==book["inputs"] and set(x["norms"])==set(ALL)
    assert set(x["replies"])==set(MODES)
    tag = n+" "+book["first"]
    for k in ALL:
        data = x["norms"][k]
        assert len(data)==2
        row = []
        for i,nums in enumerate(data):
            present = not i or n[0] in "CP"
            assert len(nums)==(COUNT if present else 0)
            if present:
                assert np.isfinite(nums).all() and min(nums)>=0
                row.append(f"{float(np.median(nums)):.6g}/{int(np.count_nonzero(nums))}")
            else:
                row.append("-")
        lines.append(tag+" "+k+" gap "+" ".join(row))
    def shaped(y):
        return np.array(y,dtype=object).reshape(COUNT,2,2,2)
    # [pair,first-name variant,wording,asked about first or second animal]
    reply = {k:shaped(validate_answers(x["replies"][k],c,COUNT*8)) for k in MODES}
    for k,j in REPEAT.items():
        assert np.array_equal(reply[k+"other"],reply[j][:,::-1])
        if n[0] in "FG":
            assert np.array_equal(reply[k+"wire"],reply[k+"other"])
            assert np.array_equal(reply[k+"node"],reply[k+"recover"])
    results = [{},{}]
    for k in MODES:
        gold = shaped(book["targets"][k[0]])
        ok = reply[k]==gold
        for word in range(2):
            yes = ok[:,:,word].all(1)
            counts = [int(yes[:,j].sum()) for j in (0,1)]+[int(yes.all(1).sum())]
            results[word][k] = counts
            again = (int((~ok[:,:,word,0]&ok[:,:,1-word,0]).sum()),
                     int((~ok[:,:,word,1]&ok[:,:,1-word,1]).sum()))
            line = [tag,str(word),k,*map(str,counts),*map(str,again)]
            for person in range(2):
                hist = Counter(classify(book,k,i,person,item,target)
                               for i,(item,target) in enumerate(zip(reply[k][:,:,word,person].flat,
                                                                   gold[:,:,word,person].flat,strict=True)))
                assert sum(hist.values())==2*COUNT and set(hist)<=set(ERRORS)
                line += [str(hist[j]) for j in ERRORS]
            lines.append(" ".join(line))
    return results,reply


def decision(x,arm):
    def hit(k,j,percent):
        return x[k][j]*100>=COUNT*percent
    def gain(high,low,points):
        return (x[high][0]-x[low][0])*100>=COUNT*points
    a = all(hit(k,0,85) and hit(k,2,80) for k in "SWGD")
    b = all(hit(k,2,80) for k in "PJCR")
    f = a and all(gain(j,k,30) and hit(k,1,75) for k,j in (("P","W"),("J","G")))
    c = a and gain("J","C",25) and all(hit(k,1,75) for k in "JC") and hit("J",0,50)
    y = (a and x["C"][0]*100<=30*COUNT and hit("C",1,75)
         and hit("R",0,75) and x["R"][1]*100<=30*COUNT)
    def successful(mode):
        return all(hit(k+mode,0,60) and gain(k+mode,k,25) and gain(k+mode,k+"other",50) for k in REPEAT)
    e = successful("recover")
    marks = dict(A=a,B=b,F=f,K=c,Y=y,E=e)
    if arm in "CP":
        marks["L"] = e and successful("wire") and all(gain(k+"wire",k+"node",25) for k in REPEAT)
    return marks


def report(export=False,tag="PW1"):
    folder = HERE/"results"/"PWN"
    c = Codec()
    lines = ["PWN | "+tag+" | Two names. Each trial has two variants of the first name.",
             "Row columns. Run, first pet, wording, condition, first second both (pairs of 192),",
             "other wording fixes first second (individual cases of 384), then twice",
             "right other refuse stale invent rest out of 384. First name then second.",
             "Other = correct subject with name of other current pet. Stale = own earlier name.",
             "Invent = another valid name with correct subject. Rest includes malformed responses.",
             "Gap columns median RMS/count nonzero out of 192. Nodes, then links if present.",
             "For diagnostic recovery grade the first name only. Reference for each row is its ordinary target."]
    lines.append("Replay rows. Changed whole replies out of all modes, differing single scores")
    lines.append("above auxiliary tolerance, token differences in direct replay, peaks single and double.")
    all_marks = {}
    samples = []
    for seed in "123":
        books = {k:cases(c,int(seed),k) for k in ORDER}
        assert books["dog"]["names"]==books["cat"]["names"]
        assert books["dog"]["front"].equal(books["cat"]["front"])
        for arm in "CFGP":
            n = arm+seed
            fn = f"PWN_{tag}_{n}_precise.json"
            data = load_json((WORK if export else folder)/fn)
            assert data["meta"]==load_json(HERE/"results"/tag/f"{tag}_{n}_result.json")["model"]
            assert set(data["cases"])==set(ORDER)
            for s,b in books.items():
                current,original = data["cases"][s],data["single"][s]
                rows,answers = compare(c,b,current,n,lines)
                _,prior = compare(c,b,original,n,[])
                diffs = sum(int((answers[k]!=prior[k]).sum()) for k in MODES)
                for x in (original,current):
                    assert len(x["shift"])==3
                    for v in x["shift"]:
                        assert np.isfinite(v["peak"]) and v["elements"]==272400
                        assert 0<=v["above"]<=v["elements"] and 0<=v["tokens"]<=48*25
                assert all(not (v["tokens"] or v["above"]) for v in current["shift"])
                assert all(v["peak"]<=1e-6 for v in current["shift"])
                a = sum(v["above"] for v in original["shift"])
                r = sum(v["tokens"] for v in original["shift"])
                peak = max(v["peak"] for v in original["shift"])
                tight = max(v["peak"] for v in current["shift"])
                lines.append(f"{n} {s} numeric {diffs}/{len(MODES)*COUNT*8} {a} {r} {peak:.5g} {tight:.5g}")
                for i,x in enumerate(rows):
                    all_marks[n,s,i] = decision(x,arm)
                if seed=="1":
                    if arm=="C":
                        samples.append(s+" first pair  "+repr(b["example"]))
                    for k,a in answers.items():
                        samples.append(n+" "+s+" "+k+" "+repr(a[0].tolist()))
            if export:
                save_json(folder/fn,data,compact=True)
    lines.append("A one. B both. F second causes drop. K correction causes drop. Y recent. E repair. L links.")
    for arm in "CFGP":
        keys = list(all_marks[arm+"1",ORDER[0],0])
        sub = {k:v for k,v in all_marks.items() if k[0][0]==arm}
        for (n,s,i),r in sub.items():
            lines.append(n+" "+s+" "+str(i)+" "+" ".join(k+("+" if a else "-") for k,a in r.items()))
        predict = set("AFY" if tag=="PW1" else "AF") if arm=="C" else set()
        yes = [k for k in keys if all(d[k] for d in sub.values())]
        wrong = [k for k in keys if (k in yes)!=(k in predict)]
        lines.append(arm+" pass "+(" ".join(yes) or "none")+"  wrong "+(" ".join(wrong) or "none"))
    base = "digest" if tag=="PW1" else "second"
    for label,list_of_lines in ((base,lines),(base+"_examples",samples)):
        text = "\n".join(list_of_lines)+"\n"
        name = folder/(label+".txt")
        if export:
            name.write_text(text,encoding="utf-8",newline="\n")
        assert name.read_text(encoding="utf-8")==text
    print("\n".join(lines))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source",choices=tuple(FACTORY),default="PW1")
    p.add_argument("--export",action="store_true")
    a = p.parse_args()
    report(a.export,a.source)
    if not a.export and a.source=="PW1" and (HERE/"results"/"PWN"/"second.txt").exists():
        report(False,"PW1R")
