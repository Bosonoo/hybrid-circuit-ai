"""N2R. Verify every owner, both restarts, retention and the crossed comparisons."""
from pathlib import Path
from statistics import mean
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from lessons import HERE,WORK,load_json,save_json
from night_report import measure,pct,pool
from silent_report import grade
from project_report import ORDER

SETS = ("","f","n")
EXPECT = {a:dict(F=a=="G",B=False,D=False,T=True,R=False,C=True,I=True) for a in "CG"}
CONTROLS = ("G6","S6","A","FullF","FullB","FullD")


def compare(values):
    def joint(code,key):
        return pct(values[code][key])
    decisions = {}
    for key,low,high in (("G6","guided6","guided"),("S6","signed6","signed")):
        decisions[key] = joint(high,"direct")-joint(low,"direct")>=10
    decisions["A"] = min(joint("act",k)-joint("guided",k) for k in ("direct","blind"))>=-5
    return decisions


def report(export):
    root = HERE/"results"
    folder = root/"N2R"
    lines = ["N2R | Using simultaneous activity in the same circuit. Each row is a single seed and sample.",
             "D original, F new to N2, N new to N2R. Low is primary. Full is a predeclared control.",
             "Direct /64, changes /24, stale /24, held /128, bare and live /64. Second night /16 then /32.",
             "All owners count on F and N. Changes in M2 paired, T1, bits per character and override.",
             "Rank of nightly change and relative norm of M outside the selected output span (Low only).",
             "Run set      seen new old held bare live kept changed kept4 changed4     M2     T1    bits  switch rank   loss"]
    controls = ["","First cold morning. Four owners. Each cell is familiar /64 and withheld /128.",
                "All conditions share exactly the same day and parent for that row.",
                "Run set     guided 6    full    signed 6    full   activity 6    full"]
    matched,counts,seen = {},{},{}
    for name in ORDER:
        def read(tag,day):
            path = folder/f"{tag}_{name}_day{day}_result.json"
            if tag in ("I1R","N2","N2f"):
                path = root/("I1R" if tag=="I1R" else "N2")/path.name
            elif export:
                save_json(path,load_json(WORK/path.name))
            x = load_json(path)
            assert x["run"]==name and x["day"]==day and len(x["owners"])==4
            assert all(z["verified"] and z["owner"]==j for j,z in enumerate(x["owners"]))
            return x
        par = load_json(root/"I1R"/f"I1R_{name}_assembly_result.json")
        original = measure(read("I1R",1),read("I1R",2))
        flags = {}
        for end,panel in zip(SETS,"DFN"):
            stats = {}
            ref = read("N2R"+end,1)
            def first(x):
                for y,z in zip(ref["owners"],x["owners"]):
                    assert y["model_parent"]==z["model_parent"]==par["model_hash"]
                    assert all(y[k]==z[k] for k in ("live","prior","inputs","frozen","owner","turns"))
            for tag,desc,method in (("N2R","Low ","act6"),("N2Xa","Full","act")):
                a,b = read(tag+end,1),read(tag+end,2)
                first(a)
                for y,z in zip(a["owners"],b["owners"]):
                    assert y["model_hash"]==z["model_parent"] and y["frozen"]==z["frozen"]
                    assert z["previous"]==y["cold"]
                    assert all(v["fit"]["sums"]==12288 for v in (y,z))
                v = measure(a,b)
                one,two = v["one"],v["two"]
                stats[method] = one
                entries = [u for x in (a,b) for u in x["owners"]]
                check = [u["inputs"] for u in entries]
                if tag=="N2R":
                    if name[0]=="G":
                        assert check==seen["C"+name[1],end]
                    assert all(not set(check)&set(q) for (n,k),q in seen.items() if n==name)
                    seen[name,end] = check
                else:
                    assert check==seen[name,end]
                rank = max(r for u in entries for r in u["fit"]["rank"])
                err = mean(k for u in entries for k in u["fit"]["relative"])
                scores = grade(v,original,err,rank,bool(end))
                counts[name,end,method] = v
                if method=="act6":
                    assert 0<=err<=1 and rank<=6
                    flags[end] = scores
                else:
                    flags[end].update({"Full"+k:scores[k] for k in "FBD"})
                x = [one[k][0] for k in ("direct","new","obsolete","blind","bare","live")]
                y = [two[k][0] for k in ("kept","changed","kept_all","changed_all")]
                changes = [v["change"][k] for k in ("M2_paired","T1","bpc","override")]
                lines.append(f"{name}   {panel} {desc}"+"".join(f"{s:4d}" for s in x)+"".join(f"{s:7d}" for s in y)+
                             "".join(f"{s:+8.4f}" for s in changes)+f"   {rank:2d}  "+(f"{err:.4f}" if method=="act6" else "    -"))
            if end!="n":
                for tag,k in (("N2Xg","guided"),("N2Xh","guided6"),("N2Xs","signed"),("N2","signed6")):
                    x = read(tag+end,1)
                    first(x)
                    if k=="guided" and not end:
                        assert all(a["cold"]==b["cold"] for a,b in zip(x["owners"],read("I1R",1)["owners"]))
                    stats[k] = {j:pool(x,"cold",j) for j in ("direct","blind")}
                flags[end].update(compare(stats))
                if not end:
                    flags[end]["I"] = pct(stats["act6"]["direct"])-pct(stats["signed6"]["direct"])>=5
                def cell(row):
                    return f"{row['direct'][0]:2d}  {row['blind'][0]:3d}"
                controls.append(f"{name}   {panel}    "+"    ".join(cell(stats[k]) for k in
                                                  ("guided6","guided","signed6","signed","act6","act")))
        matched[name] = flags
    assert len(seen)==18
    lines.extend(["","Across all three samples. 36 synthetic owners in each row, two direct formulations per fact.",
                  "One direct, exact /576 and held /1152. Two kept, changed /288, exact /576, held /1152.",
                  "Worst earlier score changes over any seed and panel on the first morning."])
    for a in "CG":
        for method in ("act6","act"):
            rows = [counts[a+s,end,method] for s in "123" for end in SETS]
            keys = (("one",("direct","exact","blind")),("two",("kept_all","changed_all","exact_all","blind_all")))
            totals = [sum(v[t][k][0] for v in rows) for t,ks in keys for k in ks]
            worst = [min(v["change"][k] for v in rows) for k in ("M2_paired","T1")]
            lines.append(f"{a} {method:4s}"+"".join(f"{n:6d}" for n in totals)+"  "+" ".join(f"{x:+8.4f}" for x in worst))
    lines.extend(controls)
    lines.extend(["","Three seeds per set. R uses the five-point floor only on D. I on D. G6, S6, A on D and F.",
                  "Run   mark        D    F    N"])
    for arm in "CG":
        for key,want in list(EXPECT[arm].items())+[(k,True) for k in CONTROLS]:
            values,tests = [],[]
            for end in SETS:
                group = [matched[arm+s][end][key] for s in "123" if key in matched[arm+s][end]]
                assert len(group) in (0,3)
                tests.extend(group)
                values.append("".join("P" if x else "F" for x in group) or "---")
            assert tests
            lines.append(f"{arm}     {key:7s}   "+"  ".join(values)+("  PASS" if all(tests) else "  FAIL")+
                         (" RIGHT" if all(tests)==want else " WRONG"))
    result = "\n".join(lines)+"\n"
    file = folder/"digest.txt"
    if export:
        file.write_text(result,encoding="utf-8",newline="\n")
    assert file.read_text(encoding="utf-8")==result
    print(result)


if __name__=="__main__":
    report("--export" in sys.argv)
