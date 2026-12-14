"""H1R. Combine the two tests, score retention and show every prediction."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,HERE,load_json,save_json
from alias_report import verify,grade,PANELS,ALT,ORDER,scores,pct
from chain_report import report as paths


def report(export):
    root = HERE/"results"
    folder = root/"H1R"
    first = verify(export,prefix="H1R",source="H1",updates=9600,expect={})
    lines = ["H1R | Joint answers tested twice with the same frozen weights. 384 histories and 192 pairs.",
             "D = three links, W = three in withheld language, S = six, N = nine, U = unknown.",
             "First scores in digest.txt. R compares to I1R. Every other decision requires both samples.",
             "Movement and answers before and after the revision on the original, then on fresh trials.",
             "Run     say hold both pairs   say hold both pairs   say hold both pairs   premature motion and ink (fresh)"]
    seen,results = {},{}
    for name in ORDER:
        def get(tag):
            return load_json(root/tag/f"{tag}_{name}_alias_result.json")
        def item(k):
            f = f"H1Rv_{name}_alias_{k}.json"
            if export:
                save_json(folder/f,load_json(WORK/f),compact=k=="examples")
            return load_json(folder/f)
        old = get("H1")
        same = first[name][0]
        new = item("result")
        ex = item("examples")
        assert new["name"]==name and new["meta"]==same["meta"] and new["salt"]==728433
        assert new["quiet"]==20 and new["motion"]==150
        for k in PANELS:
            a,b,c = old[k],same[k],new[k]
            assert a["inputs"]==b["inputs"]!=c["inputs"] and a["depth"]==b["depth"]==c["depth"]
            if name[0]=="G":
                assert c["inputs"]==seen["C"+name[1]][k]["inputs"]
            assert c["ack_n"]==a["ack_n"] and c["n"]==384
            assert len(ex[k]["statements"])==len(ex[k]["answer_key"])==2
            for key in ALT if k=="S" else ("full",):
                v = c[key]
                assert 0<=v["pairs"]*2<=v["both"]<=min(v["held"],v["sentence"])<=384
                assert v["internal"]==a[key]["internal"] and v["n"]==384
                x,y = ex[k]["turns"][key]
                assert x["centres"]==y["centres"] and x["q"]==y["q"] and x["move"]==y["move"]
                assert len(x["path"])==len(y["path"])==150
            def show(r):
                return "".join(f"{r['full'][j]:5d}" for j in ("sentence","held","both","pairs"))
            lines.append(f"{name}  {k} "+show(a)+"  "+show(b)+"  "+show(c)+
                         f"      {c['premature_motion']:4d} {c['premature_ink']:4d}")
        seen[name] = new
        initial = first[name][1]
        extra = grade(new,first[name][4])
        decision = {k:initial[k] and extra[k] for k in initial}
        decision["G"] = (pct(same["S"]["full"],"both")-pct(old["S"]["full"],"both")>=40 and
                          all(z["S"]["full"]["pairs"]>=.75*192 for z in (same,new)))
        results[name] = initial,extra,decision
    lines.append("\nS joint at ticks 1, 3, 6, 9, 12 then transfer donor, original, erased. Original then fresh.")
    for name in ORDER:
        for z in (first[name][0],seen[name]):
            s = z["S"]
            vals = [s[k]["both"] for k in ALT[:-1]]+[s["donor"]["original"]["both"],s["erase"]["both"]]
            lines.append(name+" "+"".join(f"{v:5d}" for v in vals))
    lines.append("\nChange since H1. M2, T1, named, familiar eight, picture, F1 pairs, continuous six. Points.")
    for name in ORDER:
        def read(k,tag):
            return load_json(root/"H1"/f"{tag}_{name}_{k}_result.json")
        previous = scores(read,"H1")[0]
        lines.append(name+" "+"".join(f"{a-b:+7.2f}" for a,b in zip(first[name][3],previous)))
    lines.append("\nOriginal, fresh, both. R is shared. G uses the gain and pairs test across panels.")
    for a in "CG":
        for key in "DWSNTAURG":
            want = key in "DSTAUG"
            rows = [results[a+s] for s in "123"]
            marks = lambda v:"".join("P" if row[v][key] else "F" for row in rows)
            verdict = marks(2)=="PPP"
            text = " --- ---" if key=="G" else f" {marks(0)} {marks(1)}"
            lines.append(a+" "+key+text+" "+marks(2)+(" PASS" if verdict else " FAIL")+
                         (" RIGHT" if want==verdict else " WRONG"))
    data = "\n".join(lines)+"\n"
    f = folder/"comparison.txt"
    if export:
        f.write_text(data,encoding="utf-8",newline="\n")
    assert f.read_text(encoding="utf-8")==data
    print(data)
    paths(export,"H1Rx","H1R","H1R","readings.txt")


if __name__=="__main__":
    report("--export" in sys.argv)
