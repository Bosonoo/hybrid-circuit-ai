"""Regrade every answer against fresh reconstructed histories. No private model required."""
from pathlib import Path
import re
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from chain_time_test import N,STEPS_AFTER,NAMES,DIRECTIONS,BANKS,data,metadata

PREDICT = {"C":{"A1","A2","A3","A4","H"},"G":set(),"F":set(),"P":set()}
T = STEPS_AFTER+1


def check_panel(ref,record):
    assert record.keys()=={"inputs","gold","answers"}
    assert record["inputs"]==ref["inputs"] and record["gold"]==ref["gold"]
    values = record["answers"]
    size = len(ref["gold"])
    assert len(values)==T and all(len(row)==size and re.fullmatch("[012]+",row) for row in values)
    choices = np.frombuffer("".join(values).encode(),dtype=np.uint8).reshape(T,N,-1)
    goal = np.frombuffer(ref["gold"].encode(),dtype=np.uint8).reshape(N,-1)
    return choices==goal


def summaries(panels):
    result = {}
    for k,v in panels.items():
        L = int(k[1])
        subset = np.arange(v.shape[2])
        if k.startswith("A") and L>1:
            subset = np.array([0,1,2,3,0,1,2,3])+np.repeat([0,2**L],4)
        result[k] = dict(whole=v.all(2).sum(1),eight=v[:,:,subset].all(2).sum(1),
                         individual=v.sum((1,2)),size=N*v.shape[2])
    for o in DIRECTIONS:
        queries = [panels["B"+str(j)+o] for j in range(1,5)]
        fixed = np.concatenate(queries,axis=2)
        timed = np.concatenate([v[3*j-1] for j,v in enumerate(queries,1)],axis=1)
        result["B"+o] = dict(scheduled=timed.sum(),world=timed.all(1).sum(),
                              fixed=fixed.sum((1,2)),size=timed.size)
    return result


def grades(table,name):
    z = table[name]
    other = [table[a+name[1]] for a in "CFGP" if a!=name[0]]
    def ok(l,o):
        k = "A"+str(l)+o
        x = z[k]
        t = l*3-1
        if l==1:
            return x["whole"][t]*100>=N*80
        improved = (x["eight"][t]-x["eight"][t-3])*100>=N*15
        return (improved and x["individual"][t]*100>=(90 if l==2 else 85)*x["size"] and
                x["whole"][t]*100>=(70 if l==2 else 30)*N and
                x["eight"][t]*100>=(70 if l==2 else 50)*N)
    a = {"A"+str(l):all(ok(l,o) for o in DIRECTIONS) for l in range(1,7)}
    a["H"] = all(a["A"+str(l)] for l in range(1,5)) and all(
        (z[k]["eight"][t]-peer[k]["eight"][t])*100>=10*N
        for l in range(2,5) for o in DIRECTIONS for peer in other for k,t in [("A"+str(l)+o,3*l-1)])
    a["B"] = all(
        z[k]["individual"][3*l-1]*100>=85*z[k]["size"] and
        (b["scheduled"]-b["fixed"].max())*100>=10*b["size"]
        for o in DIRECTIONS for l in range(1,5) for k,b in [("B"+str(l)+o,z["B"+o])])
    a["M"] = a["B"] and all(
        z[k]["world"]*100>=25*N and
        (z[k]["scheduled"]-peer[k]["scheduled"])*100>=10*z[k]["size"]
        for peer in other for k in ("Bf","Br"))
    return a


def verdicts(table):
    rows = []
    points = {n:grades(table,n) for n in NAMES}
    for a in "CFGP":
        for gate in points[a+"1"]:
            seq = "".join("P" if points[a+s][gate] else "F" for s in "123")
            all_ok = seq=="PPP"
            correct = all_ok==(gate in PREDICT[a])
            rows.append(" ".join([a,gate,seq,"PASS" if all_ok else "FAIL","RIGHT" if correct else "WRONG"]))
    return rows

def digest(meta,table):
    rows = ["CPT | Identical frozen CP1 fits. Each side has 96 fresh worlds per seed.",
            "f definitions then colours, r reverse. Tick zero is the one question.",
            "A from the start, B within the same eight-event history. L counts the colour.",
            "Groups are all-or-nothing. Subset fixes interior exchanges on A only.",
            "A1 four, A2..6 eight in subset. B has 32 variants each, no subset.",
            "Early is three ticks sooner for L>=2. At L1 it is tick 0 for reference.",
            "Report all tick counts in curves.txt. The experimenter chooses 3L-1.",
            "             parameters  state  practice digest"]
    for n in NAMES:
        m = meta[n]
        rows.append(f"{n} {m['total']:20} {m['state']:6}  {m['inputs']}")
    rows.append("Name test tick  all  subset early   individual       at five")
    for n in NAMES:
        for k,r in sorted(table[n].items()):
            if len(k)==2:
                continue
            t = 3*int(k[1])-1
            val = r["individual"]
            rows.append(f"{n}   {k}  {t:3}  {r['whole'][t]:3}  {r['eight'][t]:6}  "
                        f"{r['eight'][max(0,t-3)]:4}   {val[t]:5}/{r['size']:<5}   {val[5]:5}")
    rows += ["Common bank of four layers. Scheduled vs best single tick across all four questions.",
             "Name order  schedule   best   tick    five   denominator   complete /96"]
    for n in NAMES:
        for k in ("Bf","Br"):
            b = table[n][k]
            f = b["fixed"]
            rows.append(f"{n}    {k}   {b['scheduled']:7}  {f.max():5}  {f.argmax():5}   {f[5]:5}"
                        f"     {b['size']:6}       {b['world']:4}")
    rows += ["Grades per seed, followed by family decision and forecast check."]+verdicts(table)
    curves = ["CPT | Tick 0 through tick 20 in order. Groups out of 96. Individuals out of N."]
    for n in NAMES:
        for k,r in sorted(table[n].items()):
            if len(k)==3:
                for key in ("whole","eight","individual"):
                    denom = r["size"] if key=="individual" else N
                    curves.append(f"{n} {k} {key:10} N={denom:5}   "+" ".join(str(x) for x in r[key]))
    return {"digest.txt":rows,"curves.txt":curves}


def report(export=False):
    folder = HERE/"results"/"CPT"
    source = WORK if export else folder
    table,meta = {},{}
    for s in "123":
        refs = {}
        for config in BANKS:
            refs.update({k:metadata(t) for k,t in data(int(s),*config).items()})
        assert len(refs)==20
        for a in "CFGP":
            n = a+s
            path = f"CPT_{n}_result.json"
            z = load_json(source/path)
            meta[n] = load_json(HERE/"results"/"CP1"/f"CP1_{n}_result.json")["meta"]
            assert z["meta"]==meta[n] and meta[n]["name"]==n
            answers = z["panels"]
            assert answers.keys()==refs.keys()
            table[n] = summaries({k:check_panel(r,answers[k]) for k,r in refs.items()})
            if export:
                save_json(folder/path,z,compact=True)
    for file,lines in digest(meta,table).items():
        text = "\n".join(lines)+"\n"
        if export:
            (folder/file).write_text(text,encoding="utf-8",newline="\n")
        assert (folder/file).read_text(encoding="utf-8")==text
    print("\n".join(verdicts(table)))
    return table


def fixture():
    table = {}
    for a in "CFGP":
        panels = {}
        for kind,l,d in BANKS:
            for j in ([l] if kind=="A" else range(1,l+1)):
                v = np.zeros((T,N,2**(l+1)),dtype=bool)
                if a=="C":
                    v[3*j-1] = True
                panels[kind+str(j)+d] = v
        for s in "123":
            table[a+s] = summaries(panels)
        if a=="C":
            panels["A4r"][11,:,4] = False
            one = summaries(panels)["A4r"]
            assert one["whole"][11]==0 and one["eight"][11]==N
    assert all(grades(table,"C1").values()) and not any(grades(table,"G2").values())
    assert table["C2"]["Bf"]["world"]==N
    assert table["C3"]["Br"]["fixed"].max()==N*32
    assert len(verdicts(table))==36
    assert [k for k,v in grades(table,"C2").items() if v and k not in PREDICT["C"]]==["A5","A6","B","M"]
    print("Perfect schedules, wrong-time answers, interior switches, controls and marks checked")


if __name__=="__main__":
    if "--check" in sys.argv:
        fixture()
    else:
        report("--export" in sys.argv)
