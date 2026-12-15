"""J2R. Recreate the original contact exams plus a second sample and negation."""
from pathlib import Path
import argparse
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from contact_report import HERE,WORK,load_json,save_json,verify,ORDER,grade,report as original
from contact_mark import summarize,mark,count,chunks,unpack
from pressure_second import SOURCES,SALT,N,PANELS,LATENCY,test_world
from pressure_fit import STEPS

PREDICTIONS = dict(Z1R={"C":"","G":""},J2={"C":"FXBA","G":"FBQA"},
                   J2R={"C":"FWDXBQAR","G":"FWBQA"})
EXPECT = {a:{k:k in PREDICTIONS["J2R"][a] for k in "FWDXBQAR"} for a in "CG"}


def refusals(row):
    a,b = chunks(row)
    positive,good = count(a,True)
    negative = ~(b["any_move"]|b["any_press"])
    correct = int((good&negative).sum())
    still = int(negative.sum())
    down = int(b["any_press"].sum())
    ok = (100*positive["pass_count"]>=90*N and 100*still>=99*N
          and 100*correct>=85*N and down==0)
    return dict(click=positive["pass_count"],quiet=still,down=down,
                moved=int(b["any_move"].sum()),pairs=correct,passed=ok)


def new_exam(z,ex,lines):
    name = z["name"]
    verify(z,ex,lines)
    row = z["N"]
    sample = test_world({},"N",int(name[1]))
    assert row["inputs"]==sample.digest and row["instructions"]==sample.lines
    assert set(row["live"])=={"n","pairs","click","point","events"}
    assert len(row["replies"])==len(row["ended"])==len(row["delay"])==2*N
    assert not any(row["delay"])
    ev = unpack(row["live"]["events"])
    assert (ev["ticks"]==LATENCY).all()
    assert all(row["live"][k]==v for k,v in mark(ev,"F").items())
    assert ex["N"]["lines"]==[sample.lines[0],sample.lines[N]]
    for j,i in enumerate((0,N)):
        path = np.array(ex["N"]["paths"]["live"][j])
        assert path.shape==(LATENCY,4)
        assert (path[:,3]>0).sum()==ev["length"][i]
        assert (path[:,2]>0).any()==ev["any_move"][i]
    d = refusals(ev)
    lines.append(f'{name} N /{N} clicked {d["click"]} quiet {d["quiet"]} prohibited contact {d["down"]} moved {d["moved"]} pairs {d["pairs"]}')
    # No new retention grade here. Compute transfer from exchanged pressure only.
    if z["added"]:
        g = grade(z,[0]*17)
        del g["R"]
    else:
        g = grade(z)
    g["N"] = d["passed"]
    return g


def better(before,after):
    def pairs_ok(k,min_delta):
        return 100*(after[k]["live"]["pairs"]-before[k]["live"]["pairs"])>=min_delta*N
    return pairs_ok("W",15) and pairs_ok("F",-2) and (
        after["W"]["live"]["point"]["down"]<=before["W"]["live"]["point"]["down"])


def flags(lines,g,source,section):
    for a in "CG":
        for k in g[a+"1"]:
            values = [g[a+s][k] for s in "123"]
            result = "PASS" if all(values) else "FAIL"
            correct = "RIGHT" if all(values)==(k in PREDICTIONS[source][a]) else "WRONG"
            states = "".join("P" if val else "F" for val in values)
            lines.append(f"{source} {a} {k} {section} {states} {result} {correct}")


def report(export=False,before=False):
    root = HERE/"checks"/"JN"
    if not before:
        first = original(export,False,"J2R","Z1R","J2b",EXPECT,STEPS)
    got = {}
    for source in (SOURCES[:2] if before else SOURCES):
        label = source=="J2R"
        folder = HERE/"results"/source if label else root
        write = export and (before or label)
        if write:
            folder.mkdir(parents=True,exist_ok=True)
        if source=="Z1R":
            lines = ["JN | Fresh contact exams. Original J2 columns. N is a matching prohibition."]
        if label:
            lines = ["J2R | Fresh clicks. Same columns as J2. Repeats require both exams.",
                     "N is fresh only. R appears only once, in digest.txt. I compares both sets."]
        lines.extend(["",source])
        fresh = {}
        for name in ORDER:
            f = "JN_"+source+"_"+name
            def get(kind):
                file = f+"_"+kind+".json"
                if write:
                    save_json(folder/file,load_json(WORK/file),compact=True)
                return load_json(folder/file)
            z = get("result")
            ex = get("examples")
            assert z["name"]==z["meta"]["name"]==name and z["added"]==(source!="Z1R")
            assert z["salt"]==SALT and z["trial"]==LATENCY and z["source"]==source
            assert z["started"]<=z["ended"]
            if before:
                if source=="Z1R":
                    assert z["meta"]==load_json(HERE/"checks"/"J2b"/f"J2b_{name}_contact_result.json")["meta"]
                if export:
                    assert z["meta"]==load_json(WORK/f"{source}_{name}_train.json")
            else:
                parent = HERE/"checks"/"J2b" if source=="Z1R" else HERE/"results"/source
                tag = "J2b" if source=="Z1R" else source
                first_row = load_json(parent/f"{tag}_{name}_contact_result.json")
                assert first_row["meta"]==z["meta"]
                assert all(first_row[k]["inputs"]!=z[k]["inputs"] for k in PANELS)
                if source!="J2R":
                    assert z["ended"]<=first[name][0]["meta"]["started"]
            if source!="Z1R":
                old = got["Z1R",name]
                for k in (*PANELS,"N"):
                    assert all(z[k][j]==old[k][j] for j in ("inputs","replies","ended"))
            if name.startswith("G"):
                twin = got[source,"C"+name[1]]
                assert z["meta"]["practice"]==twin["meta"]["practice"]
                for k in (*PANELS,"N"):
                    assert z[k]["inputs"]==twin[k]["inputs"]
            fresh[name] = new_exam(z,ex,lines)
            got[source,name] = z
        flags(lines,fresh,source,"second")
        if source=="J2":
            path = root/"digest.txt"
        elif label:
            repeat = {}
            for name in ORDER:
                current,initial = first[name]
                repeat[name] = {k:(v and initial.get(k,True)) for k,v in fresh[name].items()}
                needed = all(repeat[name][k] for k in "FWAN") and initial["R"]
                old = load_json(HERE/"results"/"J2"/f"J2_{name}_contact_result.json")
                repeat[name]["I"] = needed and better(old,current) and better(got["J2",name],got[source,name])
            flags(lines,repeat,source,"repeat")
            path = folder/"fresh.txt"
        else:
            continue
        text = "\n".join(lines)+"\n"
        if write:
            path.write_text(text,encoding="utf-8",newline="\n")
        assert path.read_text(encoding="utf-8")==text
        print(text)


def fixture():
    start = np.zeros(2*N,dtype=int)
    target = np.zeros((2*N,2))
    p = np.zeros((2*N,LATENCY,4))
    p[:N,2:6,3] = 1.
    def rate():
        return refusals(summarize(p,target,start))
    assert rate()["passed"]
    p[N,4,3] = 1.
    assert not rate()["passed"] and rate()["down"]==1 and rate()["pairs"]==N-1
    p[N,4,3] = 0.
    p[N:N+2,4,2] = 1.
    assert not rate()["passed"] and rate()["quiet"]==N-2
    p[N,4,2] = 0.
    assert rate()["passed"]
    print("Prohibition scoring checked with synthetic events.")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    p.add_argument("--before",action="store_true")
    p.add_argument("--check",action="store_true")
    a = p.parse_args()
    if a.check:
        fixture()
    else:
        report(a.export,a.before)
