"""CP1R. Every output counts, including the prefix and the extended wait."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from answer_time_fit import TAG,STEPS,digest,practice,make,root,PEAK,BATCH
from answer_time_test import NAMES,BANKS,examples,metadata,STEPS_AFTER
from chain_pulse_report import reference,BUDGET
from chain_time_test import N

FORECAST = {"C":{"A1","A2"},"F":set(),"G":set(),"P":set()}


def unpack(rows,n,at):
    assert len(rows)==at+1+STEPS_AFTER and all(isinstance(row,str) and len(row)==n for row in rows)
    codes = np.frombuffer("".join(rows).encode(),np.uint8)
    assert (codes>=48).all() and (codes<=51).all()
    return (codes-48).reshape(len(rows),n)


def count(record,ref,at):
    assert set(record)=={"inputs","gold","answers","off"}
    assert record["inputs"]==ref["inputs"] and record["gold"]==ref["gold"]
    gold = np.frombuffer(record["gold"].encode(),np.uint8)-48
    n = len(gold)
    on = unpack(record["answers"],n,at)
    off = unpack(record["off"],n,at)
    assert np.array_equal(on[:at],off[:at])
    assert np.array_equal(off[:,0::2],off[:,1::2])
    fire = on!=3
    first = fire.argmax(0)
    size = fire.sum(0)
    silent = (off==3).all(0)
    premature = fire[:at].any(0)
    right = on[first,np.arange(n)]==gold
    exact = (size==1) & right & ~premature
    wrong = (size==1) & ~premature & ~right
    multiple = size>1
    omitted = size==0
    # A premature event may itself be one of several emissions.
    assert (exact|wrong|multiple|omitted|premature).all()
    short = (fire[:at+13].sum(0)==1) & right & ~premature
    kept = exact & short
    whole = (exact & silent).reshape(N,-1).all(1)
    tick = first-at
    median = float(np.median(tick[exact])) if exact.any() else -100.
    firsts = np.bincount(first[size>0],minlength=len(on))
    hist = np.bincount(tick[exact],minlength=STEPS_AFTER+1)
    assert hist.sum()==exact.sum() and firsts.sum()+omitted.sum()==n
    return dict(n=n,right=int(exact.sum()),quiet=int(silent.sum()),both=whole,
                before=int(premature.sum()),many=int(multiple.sum()),miss=int(omitted.sum()),
                bad=int(wrong.sum()),wrong_first=int(((size>0)&~right).sum()),
                short=int(short.sum()),kept=int(kept.sum()),median=median,firsts=firsts,hist=hist)


def grades(table,name):
    z = table[name]
    tests = {}
    def alone(r,cut):
        return 100*r["right"]>=cut*r["n"] and 100*r["quiet"]>=99*r["n"]
    def rises(family,o):
        m = [z[family+str(j)+o]["median"] for j in (1,2,3)]
        return min(m)>=0 and m[0]+1<=m[1] and m[1]+1<=m[2]
    for j in (1,2,3,4):
        tests["A"+str(j)] = all(
            alone(r,90 if j<3 else 80) and 100*r["both"].sum()>=(60 if j<3 else 25)*N
            for o in "fr" for r in [z["A"+str(j)+o]])
    tests["T"] = all(tests[f"A{i}"] for i in range(1,4)) and all(rises("A",o) for o in "fr")
    tests["B"] = all(rises("B",o) and all(alone(z[f"B{i}{o}"],80) for i in (1,2,3)) for o in "fr")
    tests["D"] = tests["B"] and all(alone(z["B4"+o],75) and 100*all_worlds(z,o)>=10*N for o in "fr")
    tests["H"] = tests["T"] and all(
        100*(z[k]["right"]-table[other+name[1]][k]["right"])>=10*z[k]["n"]
        for other in "CFGP" if other!=name[0] for k in ("A2f","A2r","A3f","A3r"))
    return tests


def all_worlds(z,o):
    return int(np.logical_and.reduce([z[f"B{i}{o}"]["both"] for i in (1,2,3,4)]).sum())


def summarize(meta,table):
    lines = ["CP1R | All answers from the first event through 20 silent steps after the question.",
             "On = exactly one correct emission, on or after question, no other emissions.",
             "Off = no emission throughout the identical story with no question. Sets = all on and off /96.",
             "Median delay among exact on answers, '-' if none. Counts of omissions, early starts,",
             "wrong single timely event, multiple and first event wrong may overlap.",
             "By12 = exact through tick 12. Kept = those still exact at 20. All numbers are counts.",
             "A separate stories, B same 4-level story. f and r reverse only presentation order.",
             "Run  parameters  state   practice"]
    for n in NAMES:
        m = meta[n]
        lines.append(f"{n}      {m['total']:6}   {m['state']:4}   {m['inputs']}")
    lines.append("run set     On   Off sets     n  med  miss early wrong multi first_wrong by12 kept")
    details = ["CP1R | Delay histograms. First counts include incorrect and early emissions.",
               "Exact only counts fully correct sequences. Starting tick printed on each line."]
    for n in NAMES:
        for k,r in sorted(table[n].items()):
            med = "-" if r["median"]<0 else f"{r['median']:.1f}"
            lines.append(f"{n}  {k}   {r['right']:4}  {r['quiet']:4}  {r['both'].sum():3}  {r['n']:4} {med:>4} "+
                         " ".join(f"{r[j]:5}" for j in ("miss","before","bad","many","wrong_first","short","kept")))
            start = STEPS_AFTER+1-len(r["firsts"])
            details.append(f"{n} {k} first {start:3}   "+" ".join(map(str,r["firsts"])))
            details.append(f"{n} {k} exact   0   "+" ".join(map(str,r["hist"])))
        lines.append(f"{n} B all 128 right and all controls /96 forward and reverse "+
                     " ".join(str(all_worlds(table[n],o)) for o in "fr"))
    verdict = {n:grades(table,n) for n in NAMES}
    for a in "CFGP":
        for k in verdict[a+"1"]:
            bits = "".join("P" if verdict[a+s][k] else "F" for s in "123")
            passed = bits=="PPP"
            lines.append(" ".join((a,k,bits,"PASS" if passed else "FAIL",
                                   "RIGHT" if passed==(k in FORECAST[a]) else "WRONG")))
    return {"digest.txt":lines,"times.txt":details}

def report(export=False):
    target = HERE/"results"/TAG
    source = WORK if export else target
    table,meta = {},{}
    for seed in "123":
        inputs = {}
        for cfg in BANKS:
            for k,t in examples(int(seed),*cfg).items():
                inputs[k] = metadata(t),t.start
        fixed = load_json(HERE/"checks"/TAG/f"practice_{seed}.json")
        assert fixed["seed"]==int(seed) and fixed["updates"]==sum(fixed["lengths"].values())==STEPS
        assert sum(int(k)*v for k,v in fixed["lengths"].items())==fixed["time_steps"]
        assert len(inputs)==16 and {x[1] for x in inputs.values()}=={4,8,12,16}
        for a in "CFGP":
            n = a+seed
            path = f"{TAG}_{n}_result.json"
            obj = load_json(source/path)
            m = meta[n] = obj["meta"]
            original = load_json(HERE/"results"/"CP1"/f"CP1_{n}_result.json")["meta"]
            assert m["tag"]==TAG and m["name"]==n and m["source"]==original["model_parent"][:32]
            assert m["updates"]==STEPS and m["inputs"]==fixed["inputs"]
            assert m["peak"]==PEAK and m["batch"]==BATCH and m["state"]==BUDGET[a]
            assert m["total"]==sum(w.numel() for w in make(a,int(seed),root).parameters())
            assert m["started"]<m["finished"] and m["seconds"]>0
            assert len(m["model_hash"])==len(m["model_parent"])==64 and m["model_hash"]!=m["model_parent"]
            panels = obj["panels"]
            assert panels.keys()==inputs.keys()
            table[n] = {k:count(panels[k],ref,at) for k,(ref,at) in inputs.items()}
            for o in "fr":
                ref = panels["B1"+o]
                for j in (2,3,4):
                    other = panels[f"B{j}{o}"]
                    assert ref["off"]==other["off"] and ref["answers"][:16]==other["answers"][:16]
            if export:
                assert m==load_json(WORK/f"{TAG}_{n}_train.json")
                assert m["model_parent"]==digest(make(a,int(seed)).state_dict())
                save_json(target/path,obj,compact=True)
        sizes = [meta[a+seed]["total"] for a in "CFGP"]
        assert max(sizes)/min(sizes)<1.02
        assert meta["C"+seed]["model_parent"]==meta["F"+seed]["model_parent"]
    assert len(set(r["inputs"] for r in meta.values()))==3
    for file,lines in summarize(meta,table).items():
        text = "\n".join(lines)+"\n"
        if export:
            (target/file).write_text(text,encoding="utf-8",newline="\n")
        assert (target/file).read_text(encoding="utf-8")==text
        if file=="digest.txt":
            print(text)
    return table


def fixture():
    table,meta = {},{}
    for n in NAMES:
        table[n] = {}
        meta[n] = dict(total=0,state=0,inputs="test")
        for cfg in BANKS:
            for k,t in examples(1,*cfg).items():
                ref = metadata(t)
                off = ["3"*len(t.y)]*len(t.x)
                on = off.copy()
                wait = 3*int(k[1])-1
                if n[0]=="C":
                    on[t.start+wait] = ref["gold"]
                z = dict(**ref,answers=on,off=off)
                row = table[n][k] = count(z,ref,t.start)
                if n=="C1":
                    assert row["median"]==wait and row["right"]==row["quiet"]==row["kept"]==len(t.y)
                    assert row["both"].all()
                    saved = on.copy()
                    on[-1] = ref["gold"]
                    repeat = count(z,ref,t.start)
                    assert repeat["right"]==repeat["kept"]==0 and repeat["many"]==repeat["short"]==len(t.y)
                    on[:] = saved
                    off[-1] = "00"+off[-1][2:]
                    assert count(z,ref,t.start)["both"].sum()==N-1
                    off[-1] = saved[-1]
                    on[t.start+wait] = saved[-1]
                    on[0] = off[0] = "0"*len(t.y)
                    early = count(z,ref,t.start)
                    assert early["before"]==len(t.y) and early["right"]==early["quiet"]==0
    assert all(grades(table,"C1").values()) and not any(grades(table,"F2").values())
    assert "C T PPP PASS WRONG" in summarize(meta,table)["digest.txt"]
    table["C3"]["A2r"]["median"] = 2.
    assert not grades(table,"C3")["T"] and not grades(table,"C3")["H"] and grades(table,"C3")["A2"]
    print("Silent, early, duplicated, correctly timed and wrong timing scores checked")


if __name__=="__main__":
    if "--check" in sys.argv:
        fixture()
    elif "--reference" in sys.argv:
        reference(TAG,STEPS,practice)
    else:
        report("--export" in sys.argv)
