"""QX. Crossover effects on the same errors. No per-turn models or choice of reply."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np

from lessons import HERE,WORK,load_json,save_json
from project_report import ORDER
from wording_trial import CODES,KEYS,TAGS,ORDINARY,CONTROLS,NEW,TICKS,B

ROOT = HERE/"results"/"QX"
LOCK = (("f2822c9fb65c6b83b0d4e8ea9f261cd7","51f88999f26d0e65604d9a352fec0e48"),
        ("262b0c62ca0dd50ddea16242fa2c06e2","f7c43eabaaf1d0dfe29fe651d3407ebc"),
        ("8ae45ee558d3e3237d432181b023d0fa","b5464501a8d2e99edb912d65e51ad40e"))


def separate(counts):
    x = np.asarray(counts)
    assert len(x) in (16,64) and np.issubdtype(x.dtype,np.integer) and x.min()>=0
    ff,fh,hf,hh,m,d = (np.arange(len(x))[:,None] & (1<<np.arange(6))>0).T
    eligible = ff&~hh
    n = lambda k:int(x[k].sum())
    y = dict(n=int(x.sum()),FF=n(ff),FH=n(fh),HF=n(hf),HH=n(hh),wrong=n(~hh),
             eligible=n(eligible),now=n(eligible&hf),past=n(eligible&fh),
             direct=n(eligible&hf&~fh),history=n(eligible&fh&~hf),
             both=n(eligible&fh&hf),neither=n(eligible&~fh&~hf),
             now_harm=n(hh&~hf),past_harm=n(hh&~fh),
             initial=n((fh!=hh)|(ff!=hf)))
    assert y["eligible"]==sum(y[j] for j in ("direct","history","both","neither"))
    if len(x)==64:
        y.update(matched=n(m),donor=n(d),fix=n(eligible&m),unrelated=n(eligible&d),
                 matched_harm=n(hh&~m),donor_harm=n(hh&~d))
    return y


def combine(items,keys):
    return {k:sum(items[j][k] for j in keys) for k in items[keys[0]] if all(k in items[j] for j in keys)}


def immediate(x,minimum):
    return (x["eligible"]>=minimum and x["now"]*100>=65*x["eligible"] and
            (x["now"]-x["past"])*100>=25*x["eligible"])


def assess(x,stories):
    by_turn = {}
    assert len(stories)==4
    for i,k in enumerate(CODES):
        modes = ORDINARY+(CONTROLS if k in KEYS else ())
        hist = x["patterns"][k]
        assert len(hist)==2**len(modes)
        v = separate(hist)
        assert v["n"]==B
        for mode in modes:
            s = x["events"][k][mode]
            assert v[mode]==s["exact"]<=s["complete"]<=B
            assert max(s["movement"],s["contact"])<=B-s["quiet"]<=s["movement"]+s["contact"]
        for m in ("HH","FF"):
            assert v[m]==x[m]["speech"][k]["exact"]
        seen = np.zeros(len(hist),int)
        for example in stories:
            item = example[i]
            assert item["turn"]==k and item["F"]!=item["H"]
            delivered = item["out"]
            bits = sum((2**j)*(delivered[m]["ended"] and delivered[m]["said"]==item["goal"])
                       for j,m in enumerate(modes))
            seen[bits]+=1
        assert (seen<=hist).all()
        by_turn[k] = v
    assert by_turn["hello"]["initial"]==0
    for m in ("HH","FF"):
        assert x[m]["exact"]==sum(v[m] for v in by_turn.values())
        assert all(sum(x["events"][j][m][k] for j in CODES)==x[m]["hand"][out] for k,out in
                   (("movement","move"),("contact","ink"),("quiet","quiet")))
    u = combine(by_turn,CODES[1:])
    v = combine(by_turn,KEYS)
    n = v["eligible"]
    flags = dict(E=True,F=100*x["FF"]["all"]["exact"]>=80*B,C=immediate(u,256),M=immediate(v,128),
                 A=n>=128 and 100*v["fix"]>=25*n and 100*(v["fix"]-v["unrelated"])>=20*n)
    return flags,by_turn,dict(later=u,main=v)


def get(name,export):
    def take(t):
        target = ROOT/f"QX_{name}_{t}.json"
        if export:
            save_json(target,load_json(WORK/target.name),compact=t=="examples")
        return load_json(target)
    row = take("result")
    ex = take("examples")
    ref = load_json(ROOT.parent/"Q1R"/f"Q1Rw_{name}_social_result.json")
    assert row["name"]==name and row["salt"]==NEW and row["ticks"]==TICKS
    assert row["meta"]==ref["meta"] and ref["ended"]<=row["started"]<=row["ended"]
    assert row["base"]==ref["inputs"] and row["original"]["HH"]==ref["B"]
    assert row["order"]==list(ORDINARY+CONTROLS)
    assert tuple(row[k]["inputs"] for k in TAGS)==LOCK[int(name[1])-1]
    return row,{tag:assess(row[tag],ex[tag]) for tag in TAGS}


def report(export=False):
    rows = {}
    lines = ["QX | Change the current input or the earlier wording. Exact full answers.",
             "F familiar, H held. First letter earlier words, second letter current words.",
             "Only FF and HH are complete visits /512. Each other count is a separate reply.",
             "Eligible = FF right and HH wrong. Later /5632 excludes the opening. Main /2560 needs memory.",
             "Now = HF rescue. Past = FH rescue. Now only, past only, both, neither partition eligible.",
             "Harm = previously correct HH reply lost. No improvements are used in actual conversations.",
             "Model panel FF HH whole | scope FF FH HF HH eligible now past now-only past-only both neither now-harm past-harm"]
    for name in ORDER:
        r,t = get(name,export)
        if name[0]=="G":
            ref = rows["C"+name[1]][0]
            assert ref["meta"]["practice"]==r["meta"]["practice"]
            assert all(abs(ref["meta"][k]/r["meta"][k]-1.)<.01 for k in ("total","trainable"))
            assert all(ref[tag]["inputs"]==r[tag]["inputs"] for tag in TAGS)
        rows[name] = r,t
        for tag,(marks,by,groups) in t.items():
            whole = [r[tag][m]["all"]["exact"] for m in ("FF","HH")]
            for key,g in groups.items():
                spots = [g[j] for j in (*ORDINARY,"eligible","now","past","direct","history","both","neither",
                                       "now_harm","past_harm")]
                lines.append(f"{name} {tag:8} {whole[0]:3} {whole[1]:3} {key:5} "+" ".join(f"{v:4}" for v in spots))
    lines += ["","Main turns, matched and unrelated matrix swap. Total right /2560. Fixed from eligible, lost from HH.",
              "Model panel HH matched unrelated eligible fixed-matched fixed-unrelated harm-matched harm-unrelated"]
    for name,(r,t) in rows.items():
        for tag,(_,_,g) in t.items():
            lines.append(f"{name} {tag:8} "+" ".join(f"{g['main'][k]:4}" for k in
                         ("HH","matched","donor","eligible","fix","unrelated","matched_harm","donor_harm")))
    lines += ["","Both panels and three seeds together. Each turn /3072 including repeated people in a set.",
              "Model turn FF FH HF HH eligible now-only past-only both neither"]
    for arm in "CG":
        for k in CODES:
            counts = sum(np.array(rows[arm+i][0][tag]["patterns"][k]) for i in "123" for tag in TAGS)
            t = separate(counts)
            lines.append(f"{arm} {k:10} "+" ".join(f"{t[j]:4}" for j in
               (*ORDINARY,"eligible","direct","history","both","neither")))
        for k in "EFCMA":
            ok = [[rows[arm+i][1][tag][0][k] for i in "123"] for tag in TAGS]
            passed = all(map(all,ok))
            lines.append(f"{arm} {k} "+" ".join("".join("P" if x else "F" for x in p) for p in ok)+
                         (" PASS" if passed else " FAIL")+(" RIGHT" if passed==(k in "EFC") else " WRONG"))
    body = "\n".join(lines)+"\n"
    path = ROOT/"digest.txt"
    if export:
        path.write_text(body,encoding="utf-8",newline="\n")
    assert body==path.read_text(encoding="utf-8")
    print(body)


if __name__=="__main__":
    report("--export" in sys.argv)
