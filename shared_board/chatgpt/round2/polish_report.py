"""W1R on previously tested stories and new ones, then compare endpoints."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from project_report import verify,ORDER,pct
from lessons import HERE,load_json

PRED = dict(C=dict(D=True,C=True,N=False,L=True,A=True,Q=True,R=True),
            G=dict(D=True,C=False,N=False,L=False,A=False,Q=True,R=True))


def report(export=False):
    verify(export,"W1R",PRED,7200)
    verify(export,"W1Rf",PRED,7200,"W1R")
    rows = ["W1R | Speech / both outputs on matching pairs in the original conditional stories.",
            "Speech is exact summaries across both branches /384. Pairs require both outputs in both histories /192.",
            "Run  said_before said_after  old_pairs new_pairs  gain_pp  fresh_said fresh_pairs"]
    speech,gain = {},{}
    folder = HERE/"results"
    for name in ORDER:
        before,after,fresh = [load_json(folder/k/f"{k}_{name}_sessions_result.json") for k in ("W1","W1R","W1Rf")]
        assert before["panels"]==after["panels"]!=fresh["panels"]
        assert after["meta"]==fresh["meta"]
        assert all(before["meta"][k]==after["meta"][k] for k in ("state","total","trainable"))
        def say(z):
            return z["C_yes"]["sentence"]+z["C_no"]["sentence"]
        diff = 100*(after["C_pairs"]-before["C_pairs"])/192
        gain[name] = diff>=40.
        speech[name] = all(pct(z[k],"sentence")>=95. for z in (after,fresh) for k in ("C_yes","C_no"))
        rows.append(f"{name}       {say(before):3d}        {say(after):3d}         {before['C_pairs']:3d}       "
                    f"{after['C_pairs']:3d}   {diff:+6.2f}        {say(fresh):3d}       {fresh['C_pairs']:3d}")
    for arm in "CG":
        for key,flags,pred in (("gain",gain,arm=="C"),("speech",speech,True)):
            passed = [flags[arm+s] for s in "123"]
            rows.append(f"{arm} {key} "+''.join("P" if x else "F" for x in passed)+
                        (" PASS" if all(passed) else " FAIL")+(" RIGHT" if all(passed)==pred else " WRONG"))
    data = "\n".join(rows)+"\n"
    path = folder/"W1R"/"paired.txt"
    if export:
        path.write_text(data,encoding="utf-8",newline="\n")
    else:
        assert path.read_text(encoding="utf-8")==data
    print(data)


if __name__=="__main__":
    report("--export" in sys.argv)
