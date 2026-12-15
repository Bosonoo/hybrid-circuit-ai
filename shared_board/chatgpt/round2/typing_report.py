"""B1t. All sentences, possible readings, motor events and per-group ceilings."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from typing_cases import ROOT,N,SALT,KINDS,check,fingerprint
from lessons import HERE,WORK,load_json,save_json,words
from candidate_model import NAMES

EXPECT = {k:k in "CQB" for k in KINDS+"QB"}
TICKS = 40
EXACT = ("codes","selection","key","write","voltage","names")


def recount(rows,records):
    total = dict(exact=0,available=0,whole=0,changed=0,kept=0,stale=0,quiet=0,
                 ink=0,move=0,first=0,unfinished=0,most=0,offered=0,literal=0)
    assert len(rows)==len(records)==N
    for x,answers in zip(rows,records):
        assert len(answers)==4
        n = a = 0
        for i,r in enumerate(answers):
            t,y = x["targets"][i],r["voice"]
            wanted = x["values"][i]
            exact = r["done"] and t==y
            assert len(r["offer"])==2
            possible = wanted in r["offer"]
            if exact:
                assert possible and any(r["offer"][j]==wanted for j in r["via"])
            n += int(exact)
            a += int(possible)
            total["unfinished"] += int(not r["done"])
            total["literal"] += int(wanted in words(y))
            total["quiet"] += int(not(r["move"] or r["ink"]))
            total["move"] += int(r["move"])
            total["ink"] += int(r["ink"])
            total["changed" if i==x["changed"] else "kept"] += int(exact)
            total["stale"] += int(i==x["changed"] and x["stale"] in words(y))
            total["first"] += int(exact and x["order"][0]==i)
        total["whole"] += int(n==4)
        total["exact"] += n
        total["available"] += a
        total["most"] = max(total["most"],n)
        total["offered"] = max(total["offered"],a)
    assert total["exact"]==total["kept"]+total["changed"]
    return total


def grade(z,signals):
    def pass_(x):
        return (x["exact"]>=.9*4*N and x["whole"]>=.7*N and x["changed"]>=.9*N
                and x["kept"]>=.9*3*N and x["stale"]<=.05*N)
    decisions = {k:pass_(z[k]) for k in KINDS}
    decisions["B"] = (all(signals[k]==0 for k in EXACT) and z["K"]["most"]<=z["K"]["offered"]<=2)
    decisions["Q"] = min(z[k]["quiet"] for k in "CK")>=.99*N*4
    return decisions


def analyze(x,book,lines):
    results = {}
    largest = {}
    name = x["name"]
    for label in ("base","shared"):
        u = x[label]
        hist = u["history"]
        assert len(hist)==N and all(len(h)==5 for h in hist)
        moves,ink = [sum(y[k] for h in hist for y in h) for k in ("move","ink")]
        lines.append(f"{name} {label} 960 statements, motion {moves}, contact {ink}")
        for kind,records in u["records"].items():
            results[kind] = s = recount(book[label],records)
            columns = ("exact","available","whole","changed","kept","stale","quiet",
                       "move","ink","first","unfinished","most","offered","literal")
            lines.append(f"{name} {kind}  "+" ".join(f"{s[k]:4}" for k in columns))
            if kind in "CKV":
                largest[kind] = {k:max(u[kind][k] for u in x[label]["checks"])
                                 for k in (*EXACT,"full")}
                assert all(v>=0 for v in largest[kind].values())
    clean = x["base"]["records"]["C"]
    series = x["base"]["records"]["S"]
    assert all(a[t["order"][0]]==b[t["order"][0]]
               for t,a,b in zip(book["base"],clean,series,strict=True))
    lines.append(name+" K largest signal differences "+" ".join(f"{k} {v:.7g}" for k,v in largest["K"].items()))
    return results,grade(results,largest["K"])


def report(export=False):
    root = HERE/"results"
    folder = root/"B1t"
    records = {}
    lines = ["B1t | Four known roles. One correction. All actual sentences saved in matching result files.",
             "C clean, F framing typo, K key typo, S four clean questions in sequence, V wider name alphabet with key typo.",
             "768 questions per seed. 192 groups, 192 corrected and 576 other names. Stale /192.",
             "First is a random first question /192. Most and offered are maxima in any one group.",
             "Run   exact avail all4 edit kept stale quiet move ink first fail max offer literal"]
    for name in NAMES:
        before = load_json(root/"B1p"/f"B1_{name}_package_result.json")
        path = folder/f"B1t_{name}_typing_result.json"
        if export:
            save_json(path,load_json(WORK/path.name),compact=True)
        x = load_json(path)
        assert x["name"]==name and x["identity"]==before["identity"]
        assert x["ticks"]==TICKS and before["ended"]<=x["started"]<=x["ended"]
        book = load_json(ROOT/f"questions{name[1]}.json")
        assert book["salt"]==SALT and book["seed"]==int(name[1]) and x["inputs"]==fingerprint(book)
        check(book)
        records[name] = analyze(x,book,lines)
        if name[0]=="G":
            left = load_json(root/"B1p"/f"B1_C{name[1]}_package_result.json")
            assert before["source"]==left["source"]
            tag = left["source"]
            c,g = [load_json(root/tag/f"{tag}_{a}{name[1]}_language_result.json")["meta"] for a in "CG"]
            assert c["practice"]==g["practice"] and abs(c["total"]/g["total"]-1.)<.01
    for arm in "CG":
        for k,value in EXPECT.items():
            marks = [records[arm+s][1][k] for s in "123"]
            lines.append(f"{arm} {k}  "+"".join("P" if y else "F" for y in marks)+
                         ("  PASS" if all(marks) else "  FAIL")+("  RIGHT" if all(marks)==value else "  WRONG"))
    txt = "\n".join(lines)+"\n"
    path = folder/"digest.txt"
    if export:
        path.write_text(txt,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==txt
    print(txt)
    return records


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    report(ap.parse_args().export)
