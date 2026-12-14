"""N2. Audit both cold mornings, prior controls, retained activity and predictions."""
from pathlib import Path
import sys
from statistics import mean
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from night_report import measure,pct
from project_report import ORDER

EXPECT = {a:dict(F=True,B=a=="G",D=a=="G",T=True,R=False,C=True) for a in "CG"}


def grade(value,baseline,error,rank,fresh):
    one,two = value["one"],value["two"]
    m = value["marks"]
    d = m["SL4"] if not fresh else pct(two["kept_all"])>=70 and pct(two["changed_all"])>=80
    row = dict(F=m["SL1"] and m["SL3"] and m["gain"],B=m["B"],D=d,T=m["SL2"] and m["SL5"],
               C=rank<=6 and error>=.01)
    same = min(pct(value[part][key])-pct(baseline[part][key]) for part,keys in (
        ("one",("direct","blind")),("two",("kept_all","changed_all"))) for key in keys)
    row["R"] = row["F"] and row["B"] and row["D"] and (fresh or same>=-5)
    return row


def report(export):
    root = HERE/"results"
    folder = root/"N2"
    lines = ["N2 | No questions, memories of text or answer keys supplied to the overnight update.",
             "I1R uses the original guided rehearsal. N2 uses the same days. New = other synthetic owners.",
             "Day 1 direct /64, new /24, stale /24, withheld /128. Bare and live /64. Day 2 kept and changed",
             "for the first two /16 and for all /32. New graded on all four. Retention measured on day 1.",
             "Error is mean relative norm discarded by the update. Energy is mean fraction retained.",
             "Run rule   direct new old held bare live  kept changed  all k  all c    M2      T1     bits  override  rank  error energy"]
    matched,seen = {},{}
    def values(name,tag):
        rows = []
        for day in (1,2):
            f = f"{tag}_{name}_day{day}_result.json"
            if tag!="I1R" and export:
                save_json(folder/f,load_json(WORK/f))
            r = load_json((folder if tag!="I1R" else root/tag)/f)
            assert r["run"]==name and r["day"]==day and all(v["verified"] for v in r["owners"])
            rows.append(r)
        return rows,measure(*rows)
    def show(name,tag,z,ext=""):
        fields = [z["one"][k][0] for k in ("direct","new","obsolete","blind","bare","live")]
        fields += [z["two"][k][0] for k in ("kept","changed","kept_all","changed_all")]
        change = [z["change"][k] for k in ("M2_paired","T1","bpc","override")]
        lines.append(f"{name}  {tag:5s}"+"".join(f"{v:4d}" for v in fields[:6])+
                     "".join(f"{v:7d}" for v in fields[6:])+"".join(f"{v:+8.4f}" for v in change)+ext)
    for name in ORDER:
        par = load_json(root/"I1R"/f"I1R_{name}_assembly_result.json")
        old,base = values(name,"I1R")
        show(name,"I1R",base)
        for tag in ("N2","N2f"):
            rows,value = values(name,tag)
            allrows = [a for row in rows for a in row["owners"]]
            assert all(r["baseline"]==old[0]["baseline"] for r in rows)
            checks = [x["inputs"] for x in allrows]
            if name[0]=="G":
                assert checks==seen[("C"+name[1],tag)]
            if tag=="N2f":
                assert not set(checks)&set(seen[(name,"N2")])
            seen[name,tag] = checks
            for i,(a,b) in enumerate(zip(*(row["owners"] for row in rows))):
                assert a["model_parent"]==par["model_hash"] and a["model_hash"]==b["model_parent"]
                assert a["frozen"]==b["frozen"] and a["cold"]==b["previous"]
                assert all(len(v["model_hash"])==64 and v["model_parent"]!=v["model_hash"] for v in (a,b))
                if tag=="N2":
                    assert all(a[k]==old[0]["owners"][i][k] for k in ("prior","live","turns"))
            rank = max(r for x in allrows for r in x["fit"]["rank"])
            errs = [v for x in allrows for v in x["fit"]["relative"]]
            energy = [v for x in allrows for v in x["fit"]["energy"]]
            assert len(errs)==len(energy)==16
            assert all(0<=v<=1 and abs(1-v*v-e)<1e-7 for v,e in zip(errs,energy))
            ext = f"   {rank:2d}  {mean(errs):.4f} {mean(energy):.4f}"
            show(name,"New" if tag=="N2f" else tag,value,ext)
            matched[name,tag] = grade(value,base,mean(errs),rank,tag=="N2f")
    lines.extend(["","Per seed. Guided comparison for R applies only to original owners."])
    for a in "CG":
        for k,want in EXPECT[a].items():
            outcomes = [[matched[a+s,tag][k] for s in "123"] for tag in ("N2","N2f")]
            decision = all(all(group) for group in outcomes)
            marks = " ".join("".join("P" if v else "F" for v in group) for group in outcomes)
            lines.append(f"{a} {k}  {marks} "+(" PASS" if decision else " FAIL")+(" RIGHT" if decision==want else " WRONG"))
    data = "\n".join(lines)+"\n"
    path = folder/"digest.txt"
    if export:
        path.write_text(data,encoding="utf-8",newline="\n")
    else:
        assert path.read_text(encoding="utf-8")==data
    print(data)


if __name__=="__main__":
    report("--export" in sys.argv)
