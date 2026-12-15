"""V2. Compare independent and pooled local writes on matched practice."""
from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
from several_limit import (ORDER,N,PANELS,HERE,WORK,load_json,save_json,fetch,measure,
                           verify,decision,roll,finish,COLUMNS)

def retention(prefix,name,model,prior,export):
    def read(k,tag):
        path = HERE/"results"/("V2" if tag==prefix else "Q1R")/f"{tag}_{name}_{k}_result.json"
        if tag==prefix and export:
            save_json(path,load_json(WORK/path.name))
        row = load_json(path)
        assert row["name"]==name and row["meta"]==(model if tag==prefix else prior)
        return row
    def score(tag):
        old = read("language",tag)["speech"]
        main = old["chat"]
        pairs = read("follow",tag)
        chat = read("social",tag)
        assert main["paired_n"]==234 and old["familiar"]["n"]==128
        assert pairs["P"]["n"]==448 and chat["F"]["all"]["n"]==512
        return ([main["M2_paired"],main["T1"],100*old["familiar"]["all8"]/128,
                 100*pairs["P"]["pairs"]/224,100*chat["F"]["all"]["exact"]/512],
                (pairs["panels"],chat["inputs"]))
    before,tests = score("Q1R")
    after,current = score(prefix)
    assert tests==current
    return before,after,[b-a for a,b in zip(before,after)]


def grade(x,z,loss,lines):
    g = {k:decision(k,z[k]) for k in PANELS}
    g["Q"] = all(100*z[k]["quiet"]>=99*z[k]["intervals"] for k in "DC")
    g["R"] = min(loss[:2])>=-3 and min(loss[2:])>=-5
    if x["meta"]["blocked"]:
        g["B"] = verify(x,z["D"],lines)
        assert len(x["D"]["matches"])==4
        g["invariance"] = all(x["D"]["matches"]) and x["D"]["records"]==x["D"]["other"]
    else:
        g["A"] = (g["D"] and 100*z["donor"]["exact"]>=80*3*N
                  and 100*(z["D"]["exact"]-z["swap"]["exact"])>=60*3*N)
    return g


def report(export=False):
    folder = HERE/"results"/"V2"
    lines = ["V2 | V2u pooled vs V2 local letters. 192 groups per seed.",
             "Three questions (576), four on F (768). Changes and stale on C /384. Histories count statements.",
             "Swap scores a change of added letters against the original answers, donor against the alternatives.",
             "The two last rows cover questions only. Quietness is assessed on the unaltered message intervals.",
             "Run panel "+" ".join(COLUMNS)]
    marks,values,models = {},{},{}
    for tag in ("V2u","V2"):
        for name in ORDER:
            key = tag,name
            x,base = fetch(name,tag,folder,export)
            m = models[key] = x["meta"]
            assert m["updates"]==9300 and m["added"]==(181444 if name[0]=="C" else 196628)
            assert x["started"]>=m["ended"]>=m["started"]>=base["ended"]
            z = values[key] = measure(x,lines)
            before,after,loss = retention(tag,name,m,base,export)
            lines.append("  Change vs Q1R on M2, T1, 8/8, F1 P, Q1 F in points "+
                         " ".join(f"{v:+.4f}" for v in loss))
            marks[key] = grade(x,z,loss,lines)
            if name[0]=="G":
                peer = models[tag,"C"+name[1]]
                assert peer["practice"]==m["practice"]
                for k in ("total","trainable"):
                    assert abs(peer[k]/m[k]-1)<.01
            if tag=="V2":
                other = models["V2u",name]
                assert all(other[k]==m[k] for k in ("practice","model_parent","trainable","state","total"))
                marks[key]["benefit"] = (all(marks[key][t] for t in "DPA")
                                          and marks["V2u",name]["invariance"]
                                          and 4*(z["D"]["whole"]-values["V2u",name]["D"]["whole"])>=N)
    for arm in "CG":
        m = models["V2",arm+"1"]
        lines.append(f"{arm} {m['total']} parameters, {m['trainable']} active, {m['state']} state values")
        control = {k:k in ("B","P","R","Q","invariance") for k in (*PANELS,"B","R","Q","invariance")}
        expected = {k:k in ("D","P","S","A","Q") for k in (*PANELS,"A","R","Q")}
        roll("V2u",arm,marks,control,lines)
        roll("V2",arm,marks,expected,lines)
        gain = [marks["V2",arm+s]["benefit"] for s in "123"]
        lines.append(arm+" benefit "+"".join("P" if u else "F" for u in gain))
        other = "G" if arm=="C" else "C"
        advantage = (all(gain) and all(10*(values["V2",arm+s][k]["whole"]-
                     values["V2",other+s][k]["whole"])>=N for k in "WF" for s in "123"))
        lines.append(arm+" advantage "+("PASS" if advantage else "FAIL"))
    finish(folder,lines,export)
    return marks,values


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    report(ap.parse_args().export)
