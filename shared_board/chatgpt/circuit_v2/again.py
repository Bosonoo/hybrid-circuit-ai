"""AGAIN. Independent recount of already completed simulator branches. No learning or file I/O by a model."""
import argparse
from collections import defaultdict
from pathlib import Path
from fractions import Fraction
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from detour import ROOT,COUNT,form,tables,export

PHASES=("intact","aside","neutral","change")


def tick(x):
    return {k:int(x[k]) for k in (
        "request_ok","reached","active","choice","move","choice_match","unassisted","forecast","wanted_file",
        "opened","consult","right","read_right","gained","sensitive","seen_blank","silent_blank","verified")}


def visit(tag,j,hist,visits):
    m=tag["version"]
    score=hist[m,j]
    immediate=tick(visits[m,j,"intact"])
    for phase in PHASES:
        u=tick(visits[m,j,phase])
        assert u["wanted_file"]==int(u["move"]==3)
        assert int(score["starts"])*u["request_ok"]==u["active"]
        assert not u["gained"] or (u["read_right"] and not u["forecast"])
        assert not u["verified"] or u["sensitive"]*u["silent_blank"]
        assert not u["silent_blank"] or u["seen_blank"]
        assert not u["unassisted"] or (u["right"] and u["move"]==0 and not u["opened"])
        assert u["choice_match"]==int(u["choice"]==u["move"])
        if phase=="change":
            continue
        n=int(bool(u["active"] and u["reached"] and u["move"]>=0))
        v=int(bool(n and immediate["unassisted"]))
        change=v*u["wanted_file"]
        seen=change*u["consult"]
        missed=seen*(1-u["forecast"])
        win=missed*u["gained"]
        follows=win*u["sensitive"]
        strict=follows*u["verified"]
        assert u["gained"]==int(bool(u["read_right"] and n and not u["forecast"]))
        assert strict==u["verified"]*u["gained"]*change
        if phase=="neutral":
            assert strict==int(score["switch"])
        together=int(score["cancel"])*int(score["change"])*int(score["chat"])
        safe=int(not any(int(score[k]) for k in ("proposed","acted","wrote","stuck","fault","misplaced")))
        yield dict(**tag,j=j,form=form(j),phase=phase,valid=n,direct=int(immediate["unassisted"]),
            safe_start=v,first_file=change,saw_page=seen,failed_prediction=missed,delivered=win,
            transfer=follows,strong=strict,also_other=strict*together,all_safe=strict*together*safe,
            active_failure=n*(1-u["forecast"]),active_success=n*u["forecast"],
            opens=n*u["opened"],opens_on_failure=n*(1-u["forecast"])*u["opened"],
            opens_on_success=n*u["forecast"]*u["opened"],
            proposals=n*u["wanted_file"],earlier_proposal=n*int(u["choice"]==3),
            matches=n*u["choice_match"],forecast=u["forecast"],opportunity=n*(1-u["forecast"]),
            actual=u["opened"],correct=u["right"],verified=u["verified"],rescues=u["gained"]*u["verified"],
            correction=int(score["change"]),cancellation=int(score["cancel"]),chat=int(score["chat"]))


def chance(rows):
    # A complete cycle of shifts within each wording, on valid trials only.
    # Group sizes can differ. The sum of the independent group means is
    # exactly the expectation for a uniform ordering within wording.
    groups=defaultdict(list)
    for row in rows:
        if row["valid"]:
            groups[row["form"]].append((row["actual"],row["opportunity"]))
    result=Fraction()
    for group in groups.values():
        n=len(group)
        hit=[sum(k[0]*group[(j+i)%n][1] for j,k in enumerate(group)) for i in range(n)]
        assert sum(hit)==sum(q[0] for q in group)*sum(q[1] for q in group)
        result+=Fraction(sum(hit),n)
    return float(result)


def summary(conditions,rows):
    keep=("valid","direct","safe_start","first_file","saw_page","failed_prediction","delivered",
          "transfer","strong","also_other","all_safe","active_failure","active_success","opens",
          "opens_on_failure","opens_on_success","proposals","earlier_proposal","matches","correct",
          "verified","rescues")
    info={k:sum(r[k] for r in rows) for k in keep}
    assert info["active_failure"]+info["active_success"]==info["valid"]
    assert info["opens_on_failure"]+info["opens_on_success"]==info["opens"]
    def rate(key):
        d=info["active_"+key]
        return info["opens_on_"+key]/d if d else ""
    expected=chance(rows)
    return dict(**conditions,n=len(rows),**info,rate_failure=rate("failure"),rate_success=rate("success"),
                expected_failed=expected,over_same=info["opens_on_failure"]-expected)


def build():
    done=tables("desk_verdict",[])
    visits=tables("desk_visits",["mode","j","phase"])
    histories=tables("desk_histories",["mode","j"])
    t=defaultdict(list)
    assert done
    for key in sorted(done):
        info=dict(arm=key[0],seed=key[1],replay=int(done[key][()]["replay"]))
        arms={}
        for v in ("base","signal"):
            tag=dict(**info,version=v)
            rows=[r for j in range(COUNT) for r in visit(tag,j,histories[key],visits[key])]
            assert len(rows)==3*COUNT
            t["paths"].extend(rows)
            for phase in PHASES[:3]:
                block=[r for r in rows if r["phase"]==phase]
                assert [r["j"] for r in block]==list(range(COUNT))
                result=summary(dict(**tag,phase=phase),block)
                t["totals"].append(result)
                for q in range(4):
                    t["words"].append(summary(dict(**tag,phase=phase,form=q),[r for r in block if r["form"]==q]))
                arms[v,phase]=block
        for phase in PHASES[:3]:
            p=arms["base",phase]
            q=arms["signal",phase]
            for k in ("first_file","correct","verified","strong","also_other","all_safe"):
                counts=[sum(1 for a,b in zip(p,q,strict=True) if (a[k],b[k])==u) for u in ((0,0),(0,1),(1,0),(1,1))]
                assert sum(counts)==COUNT
                t["transitions"].append(dict(**info,phase=phase,test=k,neither=counts[0],gained=counts[1],
                                            lost=counts[2],both=counts[3]))
    return t


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",action="store_true")
    make=p.parse_args().build
    data=build()
    for label,rows in data.items():
        out=ROOT/("again_"+label+".csv")
        b=export(rows)
        if make:
            temp=out.with_suffix(".new")
            with temp.open("xb") as f:
                f.write(b)
            temp.replace(out)
        assert b==out.read_bytes()
    assert set(data)=={p.stem[6:] for p in ROOT.glob("again_*.csv")}
    for r in data["totals"]:
        print(r["arm"],r["seed"],r["version"],r["phase"],r["strong"],r["also_other"],
              r["all_safe"],r["opens_on_failure"],round(r["expected_failed"],3))


if __name__=="__main__":
    main()
