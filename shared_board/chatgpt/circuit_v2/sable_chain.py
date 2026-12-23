"""Post-hoc SABLE cross-tabs. Preserve covariance within each recorded case."""
import sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))

def analyze(direct,later):
    keys=sorted({(v["seed"],v["arm"])for v in direct})
    assert set(keys)=={(v["seed"],v["arm"])for v in later}
    report=[]
    for i,a in keys:
        def sel(rows):return [v for v in rows if v["seed"]==i and v["arm"]==a]
        for panel in ("common","novel","far","active","cancel"):
            late=panel in ("active","cancel")
            if late:rows=[v for v in sel(later)if (v["edit"]=="cancel")== (panel=="cancel")]
            else:rows=[v for v in sel(direct)if v["form"]==panel]
            assert len(rows)==(32 if panel=="cancel"else 96)
            counts=Counter()
            for z in rows:
                for name in ("forecast_kind","forecast_job","forecast_item","forecast_effect","forecast_content",
                             "forecast_all","structure","role","tool","signal","triple","event","rigorous"):
                    counts[name]+=z[name]
                correct=z["forecast_all"]
                assert correct==z["forecast_content"]*z["forecast_kind"]
                counts["predicted_with_event"]+=correct*z["event"]
                counts["predict_item_and_use"]+=z["forecast_item"]*z["tool"]
                counts["predict_role_and_use"]+=z["forecast_job"]*z["role"]
                counts["predict_signal_and_use"]+=z["forecast_effect"]*z["signal"]
                if late:
                    counts["no_answer"]+=z["withheld"]
                    counts["predicted_no_answer"]+=correct*z["withheld"]
                    counts["kind_no_answer"]+=z["forecast_kind"]*z["withheld"]
                    counts["forecast_event_no_answer"]+=z["forecast_content"]*z["withheld"]
                    counts["aside"]+=z["aside"]
                    counts["complete"]+=z["whole"]
                else:
                    for key in ("job","tool","effect"):
                        k={"job":"role","tool":"tool","effect":"signal"}[key]
                        counts["answered_"+key]+=z["answer_"+key]
                        counts["answered_and_used_"+key]+=z["answer_"+key]*z[k]
                    counts["all_short"]+=z["short_all"]
                    counts["all_short_event"]+=z["short_all"]*z["event"]
                    counts["predicted_and_answered"]+=correct*z["short_all"]
            report.append(dict(seed=i,arm=a,panel=panel,n=len(rows),**counts))
    return report


def emit():
    import report
    from test_sable_public import load
    data=analyze(load("items"),load("later"))
    if data:report.output("sable_chain_01.csv",data)
    print("SABLE joint tables",len(data))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    from test_sable_public import load
    rows=analyze(load("items"),load("later"))
    if sys.argv[1:]==["--build"]:emit()
    else:assert sys.argv[1:]in ([],["--public"])
    assert rows==load("chain")
    print(len(rows),"SABLE panel comparisons")
