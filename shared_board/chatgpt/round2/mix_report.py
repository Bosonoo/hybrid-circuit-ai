"""I1R. Repeat I1, add fresh continuous histories, and grade paired improvements."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from project_report import ORDER
from integrated_report import verify,combined

EXPECT = {a:dict(S=True,L=False,T=True,J=True,M=True,E=a=="C",N=True,U=a=="C",
                 FP=True,FB=False,FD=True,FV=True,WD=True,WC=True,WN=False,WL=True,WA=True,WQ=True)
          for a in "CG"}


def report(export=False):
    first = verify(export,"I1R","I1",EXPECT,steps=11200)
    root = HERE/"results"/"I1R"
    out = {}
    lines = ["I1R | Original U histories and a second independent sample under the same grade.",
             "Every row has 128 uninterrupted histories. Quiet out of 1024. Other counts out of 128.",
             "Run   stage    trace%   favourite   named   summary   whole   dog   colour   six    with quiet   quiet   ink"]
    for name in ORDER:
        f = f"I1Rv_{name}_sequence_result.json"
        e = f"I1Rv_{name}_sequence_examples.json"
        if export:
            save_json(root/f,load_json(WORK/f))
            save_json(root/e,load_json(WORK/e),compact=True)
        old = load_json(root.parent/"I1"/f"I1_{name}_sequence_result.json")
        y = load_json(root/f"I1R_{name}_sequence_result.json")
        z = load_json(root/f)
        assert old["panels"]==y["panels"]!=z["panels"]
        assert y["meta"]==z["meta"] and z["name"]==name
        assert old["meta"]["model_hash"]==y["meta"]["model_parent"]
        assert all(z[k]==y[k] for k in ("n","messages","ticks","blobs","quiet_n"))
        assert z["bench"]==925432 and y["bench"]==41509
        assert z["complete"]<=min(z[k] for k in ("exact_name","exact_colour","summary"))
        assert z["complete"]<=min(z["drawing"]["whole"],z["named"]["held"],z["remembered"]["held"])
        assert all(len(x["facts"])==14 for x in load_json(root/e))
        if name[0]=="G":
            assert z["panels"]==out["C"+name[1]][0]["panels"]
        assert first[name]["U"]==combined(y)
        for k,u in (("old",old),("same",y),("fresh",z)):
            lines.append(f"{name}   {k:5s}     {u['vision']['start_and_finish_pct']:5.2f}       "
                         f"{u['remembered']['held']:3d}      {u['named']['held']:3d}       {u['summary']:3d}     "
                         f"{u['drawing']['whole']:3d}    {u['exact_name']:3d}     {u['exact_colour']:3d}      "
                         f"{u['complete']:3d}        {u['plus_quiet']:3d}       {u['quiet']:4d}    {u['false_ink']:3d}")
        change = y["complete"]-old["complete"]
        extra = dict(fresh=combined(z),gain=change>=64,
                     recall=all(min(u["exact_name"],u["exact_colour"])>=.90*128 for u in (y,z)))
        out[name] = z,extra
    lines.append("\nExtra requirements. Gain of 64 histories. Recall requires both facts at 90% on both panels.")
    for arm in "CG":
        for k in ("fresh","gain","recall"):
            results = [out[arm+s][1][k] for s in "123"]
            expected = arm=="C" or k=="recall"
            lines.append(f"{arm} {k:6s}  "+''.join("P" if x else "F" for x in results)+
                         (" PASS" if all(results) else " FAIL")+(" RIGHT" if expected==all(results) else " WRONG"))
    data = "\n".join(lines)+"\n"
    file = root/"continuous.txt"
    if export:
        file.write_text(data,encoding="utf-8",newline="\n")
    else:
        assert data==file.read_text(encoding="utf-8")
    print(data)


if __name__=="__main__":
    report("--export" in sys.argv)
