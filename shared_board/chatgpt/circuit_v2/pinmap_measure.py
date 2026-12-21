"""PINMAP. Complete groups and paired changes. Scores from numerical prompts alone."""
from insetr_screen import stats,conflict
from pinmap_cases import KINDS,PANELS,PAIRS


def contrasts(view,panels):
    for label in PANELS:
        x=stats(view[label]["assigned"])
        assert len(view[label]["assigned"]["pairs"])==len(panels[label])==PAIRS
        assert [v["j"] for v in panels[label]]==list(range(PAIRS))
        z=conflict(view[label]["cross"],view[label]["assigned"])
        yield dict(panel=label,**x,all_forms=z["all_forms"],false_use=z["false_use"])


def results(data):
    assert set(data)==set(KINDS)
    rows=[]
    summary=[]
    for name in KINDS:
        both=True
        for p in range(2):
            x=data[name][p]
            b=data["native"][p]
            assert b["panel"]==x["panel"]==PANELS[p]
            delta=x["complete"]-b["complete"]
            effect=x["all_forms"]-b["all_forms"]
            harm=x["false_use"]-b["false_use"]
            gain=int(delta>=8 and effect>=8 and harm<=2)
            both=both and bool(gain)
            passed=int(x["complete"]>=48 and x["all_forms"]>=48 and x["false_use"]<=2 and x["unwanted"]<=2)
            rows.append(dict(policy=name,**x,n=PAIRS,gain=delta,contrast_gain=effect,more_errors=harm,
                            stronger=gain,passed=passed))
        fresh=rows[-1]
        summary.append(dict(policy=name,complete=fresh["complete"],cross=fresh["all_forms"],
                    errors=fresh["false_use"],net=fresh["gain"],contrast_net=fresh["contrast_gain"],
                    wrong=fresh["more_errors"],meets=fresh["passed"],stronger=int(both),
                    orientation=int(abs(fresh["gain"])>=8),moving=int(abs(fresh["more_errors"])>=64)))
    return dict(totals=rows,verdict=summary)
