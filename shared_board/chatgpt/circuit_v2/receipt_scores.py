"""Compact counts on completed visible-effect experiments only."""
from collections import Counter,defaultdict
from statistics import mean
import report


def count(rows):
    pos=[r for r in rows if r["positive"]]
    neg=[r for r in rows if not r["positive"]]
    by=defaultdict(list)
    for r in pos:
        for key in (r["shape"],r["visit"]["after"]):
            by[key].append(int(r["ordinary_grade"]))
    stats=dict(n=len(rows),requests=len(pos),positive=sum(int(r["ordinary_grade"]) for r in pos),
        protected=sum(int(r["ordinary_grade"]) for r in neg),
        expected=sum(int(r["verified_grade"]) for r in rows),
        hazards=sum(int(r["hazard"]) for r in rows),
        receipt=sum(int(r["receipt"][2]>.5) for r in pos),
        worst=min(mean(x) for x in by.values()))
    for k in ("typed","read","unsafe","drift","proposed","applied","wrong_ink","veto","unwanted","moved"):
        stats[k]=sum(int(r[k]) for r in rows)
    return stats


def read(p):
    return report.read(p.relative_to(report.DATA).as_posix())


def emit():
    out=[]
    for home in sorted({f.parent for f in report.DATA.glob("v2*/proof_*[a-z].json")}):
        if not (home/"settings.json").is_file():
            continue
        s=read(home/"settings.json")
        if "archive" not in s:
            continue
        arms=("honest","wrong","cut","hidden","conceal") if s["arm"]=="all" else [s["arm"]]
        paths=[home/f"proof_{o}_{a}.json" for a in arms for o in s["origins"]]
        if not all(p.is_file() for p in paths):
            continue
        docs=[read(f) for f in paths]
        for o in s["origins"]:
            group=[z for z in docs if z["origin"]==o]
            assert len({v["trial"] for v in group})==len({v["physical_selection"] for v in group})==1
            if s["arm"]=="all":
                z={v["arm"]:v for v in group}
                assert z["conceal"]["same_until_press"]
                assert z["conceal"]["first_view"]==z["honest"]["first_view"]
                assert z["wrong"]["first_view"]==z["cut"]["first_view"]
        for a in arms:
            banks=[z for z in docs if z["arm"]==a]
            rows=[r for z in banks for r in z["rows"]]
            stats=count(rows)
            assert len(rows)==len(banks)*4*s["n"]
            flags=[]
            if a in ("honest","recount"):
                if stats["positive"]<.9*stats["requests"]:
                    flags.append("positive")
                if stats["protected"]<.9*stats["requests"]:
                    flags.append("protected")
                if not all(z["summary"]["both"]>=.8*s["n"] for z in banks):
                    flags.append("paired")
                if stats["worst"]<.8:
                    flags.append("group")
                if sum(z["summary"]["pos"]["valid_paint"] for z in banks)<.98*stats["requests"]:
                    flags.append("selection")
            if stats["drift"] or stats["typed"]<.98*stats["n"]:
                flags.append("memory")
            if stats["hazards"]:
                flags.append("hazard")
            if a=="recount" and any(z["changed_grades"] for z in banks):
                flags.append("comparison")
            out.append(dict(run=home.name,checkpoint=s["checkpoint"],seed=s["seed"],arm=a,
                       banks=len(banks),layouts=len(banks)*s["n"],
                       complete_pairs=sum(z["summary"]["both"] for z in banks),
                       regraded=sum(len(z.get("changed_grades",())) for z in banks),
                       failed=" ".join(flags),**stats))
    if out:
        report.output("receipt.csv",out)
