"""HX. Verify the read-only evidence, held-word grades and causal changes."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from project_report import ORDER

EXPECT = {k:k in "FPXO" for k in "FPXRZON"}


def grade(row):
    n = row["n"]
    a = row["full"]
    f = min(a["sentence"],a["held"])>=.90*n and a["both"]>=.85*n and a["pairs"]>=.75*n/2
    f = f and a["both"]-row["erase"]["both"]>=.40*n
    p = min(a[k]["path"] for k in ("question","action"))>=.80*n
    x = row["transfer"]
    swap = x["donor"]["both"]>=.75*n and a["both"]-x["both"]>=.50*n
    result = dict(F=f,P=f and p,X=f and swap)
    for k,mode in zip("RZO",("reset","silent","flat")):
        result[k] = f and a["both"]-row[mode]["both"]>=.20*n
    return result


def report(export,prefix="HX",source="H1",parent="HX",filename="digest.txt"):
    root = HERE/"results"
    folder = root/parent
    lines = [prefix+" | Which signal carried the answer? 384 histories per line. 192 pairs.",
             "Full grades require both the spoken sentence and the last ten positions within 1.5 pixels.",
             "Path grades require every new word in order, including the terminal colour, by nearest input code.",
             "The first tick starts from the original query. Cuts swap the result of tick 3 in S and 4 in N.",
             "Every altered score is joint. Transfer grades against donor then original. Other cuts use original.",
             "Run  links   say held both pairs   path Q   go   donor own   reset silent flat erase   within5(silent)"]
    observations,decisions = {},{}
    raw = []
    seen = set()
    for name in ORDER:
        def get(file):
            if export:
                save_json(folder/file,load_json(WORK/file))
            return load_json(folder/file)
        z = get(f"{prefix}_{name}_result.json")
        ex = get(f"{prefix}_{name}_examples.json")
        assert z["name"]==name and z["meta"]==load_json(root/source/f"{source}_{name}_alias_result.json")["meta"]
        if prefix!="HX":
            old = load_json(root/"HX"/f"HX_{name}_result.json")
            assert all(z[k]["inputs"]!=old[k]["inputs"] for k in ("S","N"))
        for key,h,cut in (("S",6,3),("N",9,4)):
            row = z[key]
            assert (row["depth"],row["cut"],row["n"],row["equivalent"])==(h,cut,384,True)
            if name[0]=="C":
                assert row["inputs"] not in seen
                seen.add(row["inputs"])
            else:
                c = observations["C"+name[1]]
                assert c[key]["inputs"]==row["inputs"] and z["meta"]["practice"]==c["meta"]["practice"]
            l,r = ex[key]["trail"]
            assert len(l)==len(r)==h+1 and l[:cut]==r[:cut] and not set(l[cut:])&set(r[cut:])
            assert len(ex[key]["lines"][0])==h*3+2
            assert ex[key]["lines"][0][-2:]==ex[key]["lines"][1][-2:]
            for mode in ("full","transfer","reset","silent","flat","erase"):
                x = row[mode]
                assert x["n"]==384 and x["pairs"]*2<=x["both"]<=min(x["sentence"],x["held"])<=384
                assert x["held"]>=x["within_one"]
                for k in ("question","action"):
                    vals = x[k]["each"]
                    assert len(vals)==13 and 0<=x[k]["path_and_start"]<=x[k]["path"]<=min(vals[1:h+1])
                    assert all(0<=v<=384 for v in vals)
                    assert all(len(sample)==13 for sample in ex[key]["modes"][mode][k])
                    if mode=="full":
                        raw.append(f"{name}  {key}  {k:8}  "+" ".join(f"{v:3d}" for v in vals))
            a,x = row["full"],row["transfer"]
            assert x["both"]+x["donor"]["both"]<=384
            assert all(x[k]["each"][:cut]==a[k]["each"][:cut] for k in ("question","action"))
            vals = [a[k] for k in ("sentence","held","both","pairs")]
            paths = [a[k]["path"] for k in ("question","action")]
            changes = [x["donor"]["both"],x["both"]]+[row[m]["both"] for m in ("reset","silent","flat","erase")]
            near = abs(row["silent"]["both"]-a["both"])<=.05*384
            lines.append(f"{name}   {h:3d}  "+"".join(f"{v:5d}" for v in vals)+"   "+"".join(f"{v:5d}" for v in paths)+
                         "    "+"".join(f"{v:5d}" for v in changes)+f"       {near}")
        observations[name] = z
        long = grade(z["N"])
        decisions[name] = dict(**grade(z["S"]),N=all(long[k] for k in "FPX"))
    lines.extend(["","Nearest word right per tick, starting at input (0) and holding at the final colour.",
                  "                  "+" ".join(f"{v:3d}" for v in range(13)),*raw,""])
    for arm in "CG":
        for key,want in EXPECT.items():
            rows = [decisions[arm+s][key] for s in "123"]
            lines.append(f"{arm} {key}  "+"".join("P" if v else "F" for v in rows)+
                         ("  PASS" if all(rows) else "  FAIL")+("  RIGHT" if all(rows)==want else "  WRONG"))
    data = "\n".join(lines)+"\n"
    f = folder/filename
    if export:
        f.write_text(data,encoding="utf-8",newline="\n")
    else:
        assert f.read_text(encoding="utf-8")==data
    print(data)


if __name__=="__main__":
    report("--export" in sys.argv)
