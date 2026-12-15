"""A1. Paired letter access and equal-sized code-only controls."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guest_bound import (ORDER,COUNT,N,WORK,HERE,load_json,save_json,build,
                         get,recount,premises,marks)
from guest_panels import LABELS

EXPECT = dict(D=True,N=False,W=False,V=False,L=False,S=True,A=True,R=False)
CONTROL = dict(D=False,N=False,W=False,V=False,L=False,S=False,A=False,R=True,bound=True)


def retention(prefix,name,model,prior,export):
    def read(k,tag):
        path = HERE/"results"/("A1" if tag==prefix else "Q1R")/f"{tag}_{name}_{k}_result.json"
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


def grade(record,values,loss):
    answers = {k:marks(values[k]) for k in LABELS}
    full,none = answers["D"]
    g = dict(D=full,N=none,W=all(answers["W"]),V=all(answers["V"]),L=all(answers["L"]),
             S=100*values["series"]["perfect"]>=65*N,
             A=full and 100*(values["D"]["correct"]-values["next"]["correct"])>=40*4*N
               and 100*values["donor"]["correct"]>=75*4*N,
             R=min(loss[:2])>=-3 and min(loss[2:])>=-5)
    if record["meta"]["blocked"]:
        g["bound"] = all(premises(record[k],values[k])[0] for k in ("D","W","L"))
        # The identical intervention is an integrity requirement. The
        # blocked model cannot meet the donor criterion this way.
        assert all(z["identical"] for z in record["D"]["checks"])
        assert values["D"]==values["next"]
    return g


def report(export=False):
    results = {}
    out = ["A1 | Four new guests and their pets. Ordinary dictionary control A1u and literal current A1.",
           "192 groups. D disjoint alphabets, W new wording, V shared alphabet, L eight people.",
           "D/W/V out of 768, L 1536. Unknown and corrected out of 192. Intact out of 576 or 1344.",
           "Series all people then the unknown. Next changes only the new input, donor scores with that change.",
           "Perfect requires every known reply and a correct refusal. Any nonempty wrong refusal counts against invented.",
           "Run panel "+" ".join(COUNT)]
    tests = {}
    for prefix in ("A1u","A1"):
        for name in ORDER:
            r,ex,base = get(name,prefix,export)
            m = r["meta"]
            assert m["updates"]==10800 and m["previous"]=="Q1R" and m["parent"]==base["practice"]
            assert m["model_parent"]==base["model_hash"] and m["blocked"]==(prefix=="A1u")
            assert m["total"]==base["total"]+m["added"] and m["state"]==base["state"]
            assert m["added"]==(8980 if name[0]=="C" else 8932)
            if name[0]=="G":
                peer = results[prefix,"C"+name[1]][0]
                assert m["practice"]==peer["practice"]
                assert all(abs(m[k]/peer[k]-1.)<.01 for k in ("total","trainable","added"))
            if prefix=="A1":
                twin = results["A1u",name][0]
                assert all(m[k]==twin[k] for k in ("total","trainable","added","practice","model_parent","updates","state"))
            counts = {}
            for k in LABELS:
                rows,h = build(int(name[1]),k)
                assert r[k]["inputs"]==h and r[k]["known"]==(8 if k=="L" else 4)
                assert all(t["vocabulary"]==0 for t in r[k]["checks"])
                if k=="D":
                    assert h==get(name,"A1b",False)[0]["D"]["inputs"]
                counts[k] = recount(r[k],ex[k],rows)
                if k=="D":
                    for badge in ("series","next","donor"):
                        counts[badge] = recount(r[k],ex[k],rows,"next" if badge=="donor" else badge,badge=="donor")
            old,new,delta = retention(prefix,name,m,base,export)
            results[prefix,name] = m,counts,grade(r,counts,delta)
            label = prefix+" "+name
            for k in (*LABELS,"series","next","donor"):
                out.append(f"{label} {k:6} "+" ".join(str(counts[k][a]) for a in COUNT))
            _,v = premises(r["D"],counts["D"])
            out.append(label+" D maximum key and pet difference "+str(v["key"])+" "+str(v["pet"]))
            out.append(label+" D history acknowledgements, movements, ink /960 "+
                       " ".join(str(r["D"]["history"][q]) for q in ("ack","move","ink")))
            out.append(label+" parameters, trained and state "+" ".join(str(m[q]) for q in ("total","trainable","state")))
            tests[label] = old,new,delta
    out += ["","M2 paired, T1, familiar 8/8, F1 P pairs, Q1 familiar 12/12. Percent."]
    for key,rows in tests.items():
        for lab,row in zip(("before","after","change"),rows):
            out.append(key+" "+lab+" "+" ".join(f"{v:.2f}" for v in row))
    for experiment,expect in (("A1u",CONTROL),("A1",EXPECT)):
        for a in "CG":
            for k,mark in expect.items():
                good = [results[experiment,a+s][2][k] for s in "123"]
                out.append(f"{experiment} {a} {k} "+"".join("P" if f else "F" for f in good)+
                           (" PASS" if all(good) else " FAIL")+(" RIGHT" if all(good)==mark else " WRONG"))
    for a,b in ("CG","GC"):
        usable = all(results["A1",a+s][2][k] for k in "DSA" for s in "123")
        edge = min(results["A1",a+s][1][k]["all"]-results["A1",b+s][1][k]["all"]
                   for k in "WL" for s in "123")
        out.append(f"{a} lowest paired advantage {100*edge/N:.2f} points. Overall comparative mark "+
                   ("PASS" if usable and 100*edge>=10*N else "FAIL"))
    txt = "\n".join(out)+"\n"
    location = HERE/"results/A1/digest.txt"
    if export:
        location.write_text(txt,encoding="utf-8",newline="\n")
    assert txt==location.read_text(encoding="utf-8")
    print(txt)
    return results


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--export",action="store_true")
    report(a.parse_args().export)
