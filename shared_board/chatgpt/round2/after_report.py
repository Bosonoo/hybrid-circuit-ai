"""B1v. Scoring and integrity checks for the pressure level comparison."""
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from after_speech import HERE,WORK,B,NAMES,SETS,MODES,BLOBS,load_json,save_json

TARGET = HERE/"results"/"B1v"


def verify(out,n,k,prev):
    assert set(out["outcomes"])==set(MODES)
    assert (out["salt"],out["bench"])==SETS[k]
    assert len(out["level"])==B and all(0.<=x<=1. for x in out["level"])
    assert re.fullmatch("[a-f0-9]{24}",out["inputs"])
    rows = out["outcomes"]
    if k=="repeat":
        assert rows["A"]["vision"]==prev["vision"] and prev["bench"]==out["bench"]
    for r in rows.values():
        assert r["ticks"]==900 and r["constant"] is True
        for f in ("moved","contacts","nonzero"):
            assert 0<=r[f]<=B*900
        for f in ("position","frame","combined"):
            assert re.fullmatch("[a-f0-9]{24}",r[f])
        v = r["vision"]
        assert v["strokes"]>=B
        assert 0.<=v["start_and_finish_pct"]<=v["started_pct"]<=100.
        assert min(v["quiet_pen_pct"],v["quiet_move_pct"])>=0
        assert max(v["quiet_pen_pct"],v["quiet_move_pct"])<=100
        assert v.keys()==prev["vision"].keys()
    return rows


def score(out):
    a,b,z,t = [out["outcomes"][k]["vision"]["start_and_finish_pct"] for k in MODES]
    failed = a<=5 and b>=90
    recovered = failed and z>=90 and abs(b-z)<=5
    transferred = failed and t<=5 and abs(t-a)<=5
    high = recovered and transferred and min(out["level"])>=.5
    return dict(F=failed,R=recovered,T=transferred,L=high)


def report(export=False):
    lines = ["B1v | All six B1 packages. Same 128 simulated worlds in each group for 900 ticks.",
             "A after speech, B fresh, Z after speech level zero, T fresh with only the level from speech.",
             "The pressure blend is the same on every tick within one trace. No changed package.",
             "Movement and contact count active ticks /115200. Quiet fields are percentages.",
             "Name set mode n start% both% moved contact quiet-move% quiet-pen%"]
    scores = {}
    for n in NAMES:
        path = f"B1v_{n}_result.json"
        row = load_json((WORK if export else TARGET)/path)
        prev = load_json(HERE/"results"/"B1"/f"B1u_{n}_sequence_result.json")
        assert row["meta"]==prev["meta"] and row["blobs"]==prev["blobs"]==BLOBS
        assert row["meta"]["name"]==n and set(row["samples"])==set(SETS)
        if n[0]=="G":
            pair = load_json((WORK if export else TARGET)/path.replace("_G","_C"))
            assert pair["meta"]["practice"]==row["meta"]["practice"]
            for key in SETS:
                assert pair["samples"][key]["inputs"]==row["samples"][key]["inputs"]
        assert row["samples"]["repeat"]["inputs"]!=row["samples"]["held"]["inputs"]
        results = []
        for key in SETS:
            out = row["samples"][key]
            z = verify(out,n,key,prev)
            results.append(score(out))
            for k in MODES:
                r = z[k]
                v = r["vision"]
                lines.append(f"{n} {key:6} {k}  {v['strokes']:4} {v['started_pct']:6.2f} "
                             f"{v['start_and_finish_pct']:6.2f} {r['moved']:6} {r['contacts']:6} "
                             f"{v['quiet_move_pct']:6.2f} {v['quiet_pen_pct']:6.2f}")
            match = " ".join(f"{a}/{b} {f} {int(z[a][f]==z[b][f])}" for a,b in ("ZA","TB")
                              for f in ("frame","position"))
            v = out["level"]
            lines.append(f"{n} {key} min {min(v):.8f} max {max(v):.8f} first 48 identical  {match}")
        scores[n] = {m:all(z[m] for z in results) for m in "FRTL"}
        if export:
            save_json(TARGET/path,row,compact=True)
    for a in "CG":
        for m in "FRTL":
            seq = "".join("P" if scores[a+s][m] else "F" for s in "123")
            ok = seq=="PPP"
            lines.append(" ".join((a,m,seq,"PASS" if ok else "FAIL","RIGHT" if ok==(a=="C") else "WRONG")))
    text = "\n".join(lines)+"\n"
    digest = TARGET/"digest.txt"
    if export:
        digest.write_text(text,encoding="utf-8",newline="\n")
    assert digest.read_text(encoding="utf-8")==text
    print(text)


def fixture():
    row = dict(level=[.5],outcomes={k:dict(vision=dict(start_and_finish_pct=x))
                                   for k,x in zip(MODES,[5.,95.,90.,0.])})
    assert all(score(row).values())
    row["level"][0]=.499
    assert score(row)==dict(F=True,R=True,T=True,L=False)
    row["outcomes"]["Z"]["vision"]["start_and_finish_pct"]=89.99
    assert score(row)==dict(F=True,R=False,T=True,L=False)
    row["outcomes"]["B"]["vision"]["start_and_finish_pct"]=89.99
    assert not any(score(row).values())
    print("F R T L boundaries verified")


if __name__=="__main__":
    if "--check" in sys.argv:
        fixture()
    else:
        report("--export" in sys.argv)
