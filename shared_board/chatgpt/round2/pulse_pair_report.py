"""CAB. Audit every three-way choice and the source of the earlier clue."""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE, WORK, load_json, save_json
from pulse_pair import PAIRS, ORDER, GAPS, feedhash, cases


def grade(panel,truth,mode):
    h = hashlib.blake2b(digest_size=12)
    feedhash(h,truth)
    assert panel["inputs"]==h.hexdigest()
    assert np.array_equal(np.array(list(panel["gold"]),int),truth.y)
    gold = truth.y.reshape(-1,3)
    pred = {}
    for k,text in panel["answer"].items():
        assert len(text)==3*PAIRS and set(text)<=set("012")
        pred[k] = np.array(list(text),int).reshape(-1,3)
    y = pred["full"]
    pairs = (y[:,[0,2]]==gold[:,[0,2]]).all(1)
    row = dict(single=int((y==gold).sum()),triple=int((y==gold).all(1).sum()),pair=int(pairs.sum()))
    if mode=="one":
        return row
    assert np.array_equal(pred["same"],y)
    assert np.array_equal(pred["whole"],y[:,[2,1,0]])
    assert np.array_equal(pred["clear"][:,0],pred["clear"][:,2])
    for k in ("nodes","links"):
        if k not in pred:
            assert k=="links" and np.array_equal(pred["nodes"],pred["whole"])
            continue
        assert np.array_equal(pred[k][:,1],y[:,1])
        reverse = pred[k][pairs][:,[0,2]]==gold[pairs][:,[2,0]]
        row[k] = int(reverse.all(axis=1).sum())
        row[k+"_one"] = int((reverse.sum(axis=1)==1).sum())
    return row


def marks(arm,runs,name):
    x = runs[name]
    def pass_at(a,b):
        return min(x[g]["triple"] for g in (a,b))*100>=60*PAIRS
    def swap(k):
        return all(x[g]["pair"]>0 and 100*x[g][k]>=70*x[g]["pair"] for g in "01")
    b = pass_at("0","1")
    d = {"B":b,"L":pass_at("4","12"),"V":b and swap("nodes")}
    if arm=="C":
        d["M"] = b and swap("links")
        d["A"] = b and min(x[g]["triple"] - runs[m+name[1]][g]["triple"]
                           for m in "FG" for g in "01")*100>=10*PAIRS
    return d


def report(export=False,tag="CA1",get=cases):
    folder = HERE/"results"/"CAB"
    lines = ["CAB | "+tag+" | Both halves must matter. Individuals /2304, triples /768.",
             "One = single input, then 0, 1, 4 and 12 idle ticks between the two halves.",
             "Run               single / triple                    "]
    runs = {}
    swaps = ["","Only initially correct AU and BU pairs. Both and just one following",
             "the donor when exchanging only nodes, then only links. Denominator in first column."]
    for n in ORDER:
        fn = f"CAB_{tag}_{n}_result.json"
        if export:
            save_json(folder/fn,load_json(WORK/fn))
        x = load_json(folder/fn)
        src = load_json(HERE/"results"/tag/f"{tag}_{n}_result.json")
        assert x["meta"]==src["meta"]
        seed = int(n[1])
        a = {g:grade(x["panels"][g],get(seed,g),g) for g in GAPS}
        lines.append(n+" "+" ".join("%4d/%3d"%(a[g]["single"],a[g]["triple"]) for g in GAPS))
        for g in GAPS[1:]:
            row = a[g]
            assert ("links" in row)==(n[0]=="C")
            swaps.append(n+" %2s   %3d    %3d %3d   %3s %3s"%
                    (g,row["pair"],row["nodes"],row["nodes_one"],
                     row.get("links","-"),row.get("links_one","-")))
        runs[n] = a
    lines.extend(swaps)
    lines.extend(["","B both short, L both long, V node exchange, M link exchange, A comparison."])
    for arm in "CFG":
        by = [marks(arm,runs,arm+s) for s in "123"]
        for i,d in enumerate(by):
            lines.append(arm+str(i+1)+"  "+" ".join(k+("+" if v else "-") for k,v in d.items()))
        both = " ".join(k for k in by[0] if all(d[k] for d in by))
        lines.append(arm+" pass "+(both or "none"))
    content = "\n".join(lines)+"\n"
    path = folder/("digest.txt" if tag=="CA1" else "second.txt")
    if export:
        path.write_text(content,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==content
    print(content)
    return runs


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source",default="CA1",choices=("CA1","CA1R"))
    ap.add_argument("--export",action="store_true")
    opt = ap.parse_args()
    report(opt.export,opt.source)
    if not opt.export and opt.source=="CA1" and (HERE/"results"/"CAB"/"second.txt").exists():
        report(False,"CA1R")
