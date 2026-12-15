"""R1R. Both test sets, both arms and the control. Regenerate all counts."""
from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reply_report import (ORDER,SIZE,N,WORK,HERE,COLUMNS,KIND,SALT,scenarios,save_json,load_json,
                          check_examples,measure,grade,rate)
from echo_panels import SALT2,fresh
from echo_model import ADDED

ROOT = HERE/"results"/"R1R"
REPLAY = ("swap","donor","interrupt")


def score(z,eq,loss,control):
    plain = {k:z[k,"untouched"] for k in KIND}
    first = dict(plain,**{k:z["D",k] for k in REPLAY})
    result = grade(first,eq,loss,control)
    long = dict(plain,D=plain["L"],**{k:z["L",k] for k in REPLAY})
    result["B"] = grade(long,eq,loss,control)["A"]
    if control:
        result["I"] &= plain["L"]["speech_pair"]==0
    return result


def forecast(tag,arm,key):
    if key=="R":
        return True
    if key=="Q":
        return arm=="G"
    if tag=="R1Ru":
        return key=="I"
    return key in "DLAB"


def report(export=False):
    def read(filename):
        if export:
            save_json(ROOT/filename,load_json(WORK/filename),compact=True)
        return load_json(ROOT/filename)
    lines = ["R1R | Remember one's own reply with fast weights. Each panel has 768 visits.",
             "1 same R1 sample. 2 new names and histories and a different W question set.",
             "Whole = own, user, dog and reach. Every = all speech. Different counts first choices differing,",
             "partners both whole among these pairs. Contacts count visits with ink during the reach.",
             "Run set panel "+" ".join(COLUMNS)]
    data,proof,twins,inputs,details = {},{},{},{},[]
    for tag in ("R1Ru","R1R"):
        blocked = tag=="R1Ru"
        for name in ORDER:
            seed = int(name[1])
            key = tag+"_"+name
            initial,now = [],[]
            m = None
            for end in ("","w"):
                old = load_json(HERE/"results"/"Q1R"/f"Q1R{end}_{name}_social_result.json")
                recent = read(f"{tag}{end}_{name}_social_result.json")
                m = m or recent["meta"]
                assert recent["meta"]==m and m["name"]==name==old["name"]==recent["name"]
                assert m["blocked"]==blocked and m["updates"]==10500==m["milestones"][-1]["step"]
                assert m["started"]<=m["ended"]<=recent["started"]<=recent["ended"]
                assert m["previous"]=="Q1R" and m["model_parent"]==old["meta"]["model_hash"]
                assert m["parent"]==old["meta"]["practice"] and m["state"]==old["meta"]["state"]
                assert m["total"]==old["meta"]["total"]+ADDED and m["added"]==ADDED==12610
                assert old["inputs"]==recent["inputs"] and old["ticks"]==recent["ticks"]==60
                for mode in (("F","B") if not end else ("B",)):
                    for seq,record in ((initial,old),(now,recent)):
                        row = record[mode]["all"]
                        assert 0<=row["exact"]<=row["n"]==512
                        seq.append(row["exact"])
            twin = twins.setdefault(seed,m)
            assert twin["practice"]==m["practice"]
            assert all(abs(twin[k]/m[k]-1.)<.01 for k in ("total","trainable"))
            pair = proof.setdefault(name,m)
            assert all(pair[k]==m[k] for k in ("total","trainable","state","parent","model_parent"))
            details.append(key+" "+" ".join(map(str,initial+now+[m[k] for k in ("total","trainable","state")])))
            for j,(suffix,salt,create) in enumerate((("",SALT,scenarios),("f",SALT2,fresh)),1):
                raw = read(f"{tag}{suffix}_{name}_reply_result.json")
                ex = read(f"{tag}{suffix}_{name}_reply_examples.json")
                assert raw["meta"]==m and raw["name"]==name and m["ended"]<=raw["started"]<=raw["ended"]
                assert raw["salt"]==salt and raw["quiet"]==20 and raw["ticks"]==150 and raw["pack"]==192
                assert raw["limit"]==24 and raw["temperature"]==.8
                z = {}
                eq = True
                for kind in KIND:
                    if (seed,j,kind) not in inputs:
                        stories,view,_,h = create(seed,kind)
                        inputs[seed,j,kind] = stories,view,h
                    rows,view,h = inputs[seed,j,kind]
                    r = raw[kind]
                    assert r["inputs"]==h
                    if j==1:
                        old = load_json(HERE/"results/R1"/f"R1_{name}_reply_result.json")
                        assert old[kind]["inputs"]==h
                    else:
                        assert inputs[seed,1,kind][2]!=h
                    for k in (("untouched",)+REPLAY if kind in "DL" else ("untouched",)):
                        source = "swap" if k=="donor" else k
                        e = r[source]
                        check_examples(e,ex[kind][source],rows,view)
                        assert e["equal"]["before"] and e["first"]==r["untouched"]["first"]
                        if kind in "DL":
                            eq &= all(e["equal"].values())
                            if blocked and source=="swap":
                                eq &= e==r["untouched"] and ex[kind]["swap"]==ex[kind]["untouched"]
                        v = z[kind,k] = measure(e,rows,k=="donor")
                        label = kind if k=="untouched" else kind+"-"+k
                        lines.append(f"{key} {j} {label:11}"+"".join(f" {v[t]:5}" for t in COLUMNS))
                data[tag,name,j] = z,score(z,eq,initial[0]-now[0],blocked)
    lines += ["","Differing visits. Count, joint, swapped, donor, cut, user and dog still right on swap,",
              "then pairs with both self answers in intact use."]
    for (tag,n,j),(z,_) in data.items():
        for t in "DL":
            a = z[t,"untouched"]
            seq = [a["relevant"],a["change"]]+[z[t,k]["change"] for k in REPLAY]
            seq += [z[t,"swap"]["user_diff"],z[t,"swap"]["dog_diff"],a["speech_pair"]]
            lines.append(f"{tag}_{n} {j} {t} "+" ".join(map(str,seq)))
    lines += ["","Familiar and two held Q1 conversations /512 before then after, total, trained and state."]+details
    def marks(tag,a,j,k):
        return [data[tag,a+s,j][1][k] for s in "123"]
    attribution = all(all(marks("R1Ru",a,j,"I")) for a in "CG" for j in (1,2))
    lines += ["","First, second and both panels. R is measured once. I required for any attribution."]
    for tag in ("R1Ru","R1R"):
        for a in "CG":
            for key in data[tag,a+"1",1][1]:
                first,second = [marks(tag,a,j,key) for j in (1,2)]
                both = [x and y for x,y in zip(first,second)]
                render = lambda row:"".join("P" if x else "F" for x in row)
                ok = all(both)
                verdict = (" PASS" if ok else " FAIL")+(" RIGHT" if ok==forecast(tag,a,key) else " WRONG")
                if key in "AB" and not attribution:
                    verdict = " INVALID CONTROL"
                lines.append(f"{tag} {a} {key}  {render(first)}  {render(second)}  {render(both)}"+verdict)
    for a,b in ("CG","GC"):
        margin = min(data["R1R",a+s,j][0][k,"untouched"]["whole"]-
                     data["R1R",b+s,j][0][k,"untouched"]["whole"] for k in "WL" for s in "123" for j in (1,2))
        ok = attribution and margin*100>=10*SIZE and all(all(marks("R1R",a,j,k)) for k in "DA" for j in (1,2))
        lines.append(f"{a} minimum advantage on W and L {rate(margin,SIZE):.3f} points. Comparative "+
                     ("PASS WRONG" if ok else "FAIL RIGHT"))
    txt = "\n".join(lines)+"\n"
    path = ROOT/"digest.txt"
    if export:
        path.write_text(txt,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==txt
    print(txt)
    return data


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    report(ap.parse_args().export)
