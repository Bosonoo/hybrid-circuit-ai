"""B1n. Verify every cold restart and grade the four independent sets."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,HERE,load_json,save_json
from night_report import measure,pct
from candidate_night import PANELS,DIM,NAMES,fingerprint

ROOT = HERE/"results"
WHERE = ROOT/"B1n"
OLDER = dict(day="N2Xa",N2f="N2Xaf",N2Rn="N2Xan")
FORECAST = dict(familiar=True,corrected=True,stale=True,gain=True,held=False,kept=True,
                changed=True,frozen=True,T=False,N=False)


def grade(r,key):
    first,second = r["one"],r["two"]
    keep = pct(second["kept_all"])>=70 and (key!="day" or pct(second["kept"])>=70)
    edited = pct(second["changed_all"])>=80 and (key!="day" or pct(second["changed"])>=80)
    m = r["marks"]
    marks = dict(familiar=m["SL1"],corrected=pct(first["new"])>=80,stale=pct(first["obsolete"])<=5,
                 gain=m["gain"],held=m["B"],kept=keep,changed=edited,frozen=True)
    # No pass via averages across groups. Frozen is asserted at every read.
    return dict(**marks,N=all(marks.values()),T=m["SL2"] and m["SL5"])


def original(name,source):
    folder = ROOT/source
    speech = load_json(folder/f"{source}_{name}_language_result.json")
    mem = load_json(folder/f"{source}_{name}_memory_result.json")
    assert speech["meta"]==mem["meta"]
    baseline = {k:speech["speech"]["chat"][k] for k in DIM}
    baseline["override"] = mem["short"]["held0"]["hits"]
    return speech["meta"],baseline


def confirm(name,panel,model,baseline,days):
    x,y = days
    assert x["ended"]<=y["night_start"]
    for day,r in enumerate(days,1):
        assert r["night_start"]<=r["night_end"]<=r["started"]<=r["ended"]
        assert r["run"]==name and r["panel"]==panel and r["day"]==day
        assert r["source"]==model["source"] and r["baseline"]==baseline
        if panel in OLDER:
            prev = load_json(ROOT/"N2R"/f"{OLDER[panel]}_{name}_day{day}_result.json")
            assert [o["inputs"] for o in r["owners"]]==[o["inputs"] for o in prev["owners"]]
        for o in r["owners"]:
            assert o["fit"]["sums"]==12288 and o["fit"]["energy"]==[1.,1.]
            assert o["model_parent"]!=o["model_hash"] and o["start"]!=o["final"]
            assert o["frozen"]==model["frozen"][:32]
            assert all(len(o[k])==32 for k in ("inputs","prior_replies","cold_replies","live_replies"))
            assert max(o["fit"]["rank"])<=32
    for a,b in zip(x["owners"],y["owners"]):
        assert a["start"]==model["identity"][:32] and a["model_parent"]==model["model_hash"]
        assert a["model_hash"]==b["model_parent"] and a["final"]==b["start"]
        assert a["cold"]==b["previous"] and a["cold_replies"]==b["prior_replies"]
    return measure(x,y)


def render(export=False):
    lines = ["B1n | Morning recall in the final packages. All values except last four columns are counts.",
             "First morning familiar, exact whole, bare and live /64. Corrected and stale /24. Held /128.",
             "Second morning all four /32 kept, /32 changed. Then first two /16 each. Full /64 exact. Held /128.",
             "M2, T1 and override change in points. Error in bits per character. Compared with final day zero.",
             "Owner groups in order day, N2f, N2Rn and unseen B1new. Full recall requires every panel.",
             "Run set      fam full bare live cor old held   kept new   k2 e2  full held      M2       T1    error override"]
    groups = {}
    for name in NAMES:
        model = load_json(ROOT/"B1p"/f"B1_{name}_package_result.json")
        assert model["name"]==name
        meta,base = original(name,model["source"])
        assert model["model_hash"]==meta["model_hash"]
        if name[0]=="C":
            previous,seen = meta,{}
        else:
            assert meta["practice"]==previous["practice"]
            assert all(abs(meta[k]/previous[k]-1)<.01 for k in ("trainable","total"))
        used = set()
        for p in PANELS:
            rows = []
            for t in (1,2):
                path = WHERE/f"B1n_{p}_{name}_day{t}_result.json"
                if export:
                    save_json(path,load_json(WORK/path.name))
                rows.append(load_json(path))
            checks = [o["inputs"] for x in rows for o in x["owners"]]
            assert not set(checks)&used
            used.update(checks)
            if name[0]=="C":
                seen[p] = checks
            else:
                assert checks==seen[p]
            z = confirm(name,p,model,base,rows)
            groups[name,p] = grade(z,p)
            a = [z["one"][k][0] for k in ("direct","exact","bare","live","new","obsolete","blind")]
            b = [z["two"][k][0] for k in ("kept_all","changed_all","kept","changed","exact_all","blind_all")]
            v = [z["change"][k] for k in ("M2_paired","T1","bpc","override")]
            lines.append(f"{name}  {p:6}"+"".join(f"{n:4}" for n in a)+"  "+"".join(f"{n:4}" for n in b)+
                         "  "+"".join(f"{n:+9.4f}" for n in v))
    for a in "CG":
        for k,want in FORECAST.items():
            flags = ["".join("P" if groups[a+j,p][k] else "F" for j in "123") for p in PANELS]
            passed = all(b=="PPP" for b in flags)
            lines.append(f"{a} {k:10s} "+" ".join(flags)+("  PASS" if passed else "  FAIL")+
                         ("  RIGHT" if passed==want else "  WRONG"))
    path = WHERE/"digest.txt"
    out = "\n".join(lines)+"\n"
    if export:
        path.write_text(out,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==out
    print(out)
    return groups


if __name__=="__main__":
    render("--export" in sys.argv)
