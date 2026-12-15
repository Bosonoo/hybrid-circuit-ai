"""J2. Recompute counts from position, contact and timing evidence."""
from pathlib import Path
import argparse
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from joint_report import pct
from project_report import ORDER
from compose_report import past
from contact_mark import mark,unpack
from contact_panels import N,SALTED,PANELS,MAIN,LATENCY

EXPECT = {a:dict(F=True,W=False,D=True,X=True,B=False,Q=False,A=True,R=False) for a in "CG"}
ENTRY = {a:dict(F=False) for a in "CG"}


def grade(z,delta=None):
    def passed(i):
        q = z[i]["live"]
        if min(pct(q[s],"pass_count") for s in ("point","click"))<90 or pct(q,"pairs")<80:
            return False
        return i!="D" or sum(pct(q[s],"clean") for s in ("point","click"))>=196
    v = {i:passed(i) for i in MAIN}
    v["Q"] = all(pct(z[k]["live"],"quiet")>=99 for k in ("quiet","blank"))
    if delta is not None:
        x = z["F"]["exchange"]
        v["A"] = v["F"] and all(pct(x["donor"][k],"pass_count")>=75 and
                 pct(z["F"]["live"][k],"pass_count")-pct(x[k],"pass_count")>=50
                 for k in ("point","click"))
        v["R"] = min(delta[:3])>=-3 and min(delta[3:])>=-5
    return v


def earlier(get,label):
    both = get("both",label)
    return past(get,label)+[pct(both[k]["full"],"both") for k in ("C","G")]


def verify(z,examples,lines):
    name = z["name"]
    for kind in PANELS:
        row = z[kind]
        example = examples[kind]
        delay = row["delay"]
        assert len(row["ended"])==len(row["replies"])==len(delay)==2*N
        assert delay[:N]==delay[N:]
        if kind=="D":
            assert min(delay)>=70 and max(delay)<=190
        else:
            assert all(x==(LATENCY if kind=="blank" else 0) for x in delay)
        labels = ["live"]
        if z["added"]:
            labels += dict(F=["exchange"],D=["blind"],X=["blind"]).get(kind,[])
        assert set(labels)==set(example["paths"])
        for mode in labels:
            actual = row[mode]
            events = unpack(actual["events"])
            t = LATENCY+(max(delay) if kind=="D" else 0)
            assert (events["ticks"]==t).all()
            for j,i in enumerate((0,N)):
                path = np.asarray(example["paths"][mode][j])
                assert path.shape==(t,4)
                moves,presses = path[:,2]>0,path[:,3]>0
                assert presses.sum()==events["length"][i]
                assert presses[:delay[i]].any()==events["early_press"][i]
                assert moves[:delay[i]].any()==events["early_move"][i]
                assert (~presses[-1])==events["released"][i]
                goal = np.asarray(example["centres"][example["hue"]])
                distance = np.linalg.norm(path[:,:2]-goal[None],axis=-1)
                end = distance[-10:].max()
                assert end<=1.0001 if events["end"][i] else end>=.9999
            if kind=="B":
                for key in ("click","point"):
                    app = actual["control"][key]
                    assert set(app)=={"none","right","wrong"} and sum(app.values())==N
                lines.append(name+" Tk selections "+str(actual["control"]))
            for transfer in ([False,True] if mode=="exchange" else [False]):
                r = mark(events,kind,transfer)
                test = actual["donor"] if transfer else actual
                assert all(test[k]==v for k,v in r.items())
                label = "donor" if transfer else mode
                if kind in MAIN:
                    lines.append(f"{name} {kind} {label:8}    both {r['pairs']:3}/{N}")
                    for k in ("click","point"):
                        q = r[k]
                        columns = ("pass_count","end","stopped","still","down","one_press","one_valid","multiple",
                                   "late","contact_error","timely","timely_valid","early_move","early_press","clean")
                        lines.append(f"           {k} "+" ".join(f"{q[u]:3}" for u in columns))
                else:
                    lines.append(f"{name} {kind} /{2*N} quiet {r['quiet']} move {r['move']} pressure {r['down']}")
        ack = sum(s=="Okay." and finish for s,finish in zip(row["replies"],row["ended"]))
        lines.append(f"   {name} {kind} spoken acknowledgements {ack}/{2*N} finished {sum(row['ended'])}/{2*N}")


def report(export=False,before=False,prefix="J2",base="Z1",previous="J2b",expect=EXPECT,
           updates=6300,salt=SALTED):
    tag = previous if before else prefix
    folder = HERE/("checks" if before else "results")/tag
    lines = [tag+" | Actual presses and positions. 192 pairs on each display per seed.",
             "Click and point rows in order. Success, last ten within 1px, final within 1px,",
             "last ten idle, any contact, one press, one clean press, multiple, not released,",
             "any off target, first press within 20 ticks, timely and successful,",
             "premature motion and pressure, neither. All are counts out of 192.",
             "Exchange and donor assess identical exchanged hand signals against two targets.",
             "Blind removes displacement feedback only in the added motor units. Reaching is intact."]
    keep = {}
    for name in ORDER:
        def get(k,which=tag):
            src = which[:-1] if which.endswith("f") else which
            dest = folder if src==tag else HERE/"results"/src
            path = dest/f"{which}_{name}_{k}_result.json"
            if export and before and src==base and not path.exists():
                # The first panel may finish while the full parent audit runs.
                # The final audit always requires the public parent record.
                return load_json(WORK/path.name)
            if export and src==tag:
                save_json(path,load_json(WORK/path.name),compact=k=="contact")
            return load_json(path)
        z = get("contact")
        m = z["meta"]
        prior = get("both",base)["meta"]
        assert z["started"]<=z["ended"] and m["name"]==z["name"]==name
        assert z["source"]==(base if before else tag)
        assert z["added"]==bool(not before) and z["salt"]==salt and z["trial"]==LATENCY
        path = folder/f"{name}_first.json"
        if export:
            save_json(path,load_json(WORK/f"{tag}_{name}_contact_examples.json"),compact=True)
        verify(z,load_json(path),lines)
        if name.startswith("G"):
            twin = keep["C"+name[1]][0]
            assert twin["meta"]["practice"]==m["practice"]
            assert all(abs(twin["meta"][k]/m[k]-1.)<.01 for k in ("total","trainable"))
            assert all(z[k]["inputs"]==twin[k]["inputs"] for k in PANELS)
        delta = None
        if before:
            assert prior==m
        else:
            incoming = load_json(HERE/"checks"/previous/f"{previous}_{name}_contact_result.json")
            assert incoming["meta"]==prior and incoming["ended"]<=m["started"]
            assert m["updates"]==updates and m["previous"]==base and m["parent"]==prior["practice"]
            assert m["model_parent"]==prior["model_hash"]
            assert m["total"]-prior["total"]==m["trainable"]==(137187 if name[0]=="C" else 137131)
            assert m["state"]-prior["state"]==(41 if name[0]=="C" else 43)
            for k in PANELS:
                assert incoming[k]["inputs"]==z[k]["inputs"]
                assert incoming[k]["replies"]==z[k]["replies"]
                assert incoming[k]["ended"]==z[k]["ended"]
            for key in ("language","alias","memory","retention","follow","pictures","sequence",
                        "social","layout","route","both"):
                a,b = get(key),get(key,base)
                assert a["meta"]==m and b["meta"]==prior
                for label in ("panels","inputs"):
                    if label in a:
                        assert a[label]==b[label]
                for panel in dict(layout="SDH",alias="DS",route="DL",both="CG").get(key,""):
                    assert a[panel]["inputs"]==b[panel]["inputs"]
            # Preserve the original conditional-picture panel for the final evaluation.
            assert get("sessions")["meta"]==m
            x,y = earlier(get,base),earlier(get,tag)
            delta = [a-b for a,b in zip(y,x)]
            lines.append("Retention % paired-M2 T1 named 8/8 pictures P I1 H1-D H1-S Q1-F O1-S O1-D O1-H Y1-D Y1-L Z1-C Z1-G")
            for label,v in (("parent",x),("after ",y),("delta ",delta)):
                lines.append(f"{name} {label} "+" ".join(f"{a:6.2f}" for a in v))
        lines.append(f"{name} {m['total']} parameters, {m['trainable']} active, {m['state']} state values")
        keep[name] = z,grade(z,delta)
    for arm,pred in (ENTRY if before else expect).items():
        for k in keep[arm+"1"][1]:
            flags = [keep[arm+s][1][k] for s in "123"]
            line = f"{arm} {k} "+"".join("P" if n else "F" for n in flags)+(" PASS" if all(flags) else " FAIL")
            if k in pred:
                line += " RIGHT" if all(flags)==pred[k] else " WRONG"
            lines.append(line)
    path = folder/"digest.txt"
    text = "\n".join(lines)+"\n"
    if export:
        path.write_text(text,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==text
    print(text)
    return keep


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    ap.add_argument("--before",action="store_true")
    ap.add_argument("--base",default="Z1R")
    opt = ap.parse_args()
    if not opt.before and not opt.export:
        report(before=True,base=opt.base)
    report(opt.export,opt.before,base=opt.base)
