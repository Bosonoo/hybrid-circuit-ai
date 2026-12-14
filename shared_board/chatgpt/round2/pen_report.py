"""D1 digest from result files only. Percentages are rounded after decisions."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE, WORK, load_json, save_json
from pen_lesson import KINDS
from joint_report import pct


def share(d,k):
    return 100*d[k]/d["n"] if d["n"] else 0.


def base(d):
    return (share(d,"started")>=90 and d["coverage3"]>=.90 and d["stray"] is not None
            and d["stray"]<=.10 and share(d,"made")>=80)


def decisions(bench,retention,speech,jr,js,paired):
    b,w,z = (bench[k] for k in ("bench","words","changed"))
    q = retention["quiet"]
    r = retention["earlier"]
    u = share(b["quiet"],"up")
    speech_delta = {k:speech["speech"]["chat"][k]-js["joint"]["chat"][k] for k in ("M2","T1")}
    hand_delta = {k:pct(r[k])-pct(jr[k]) for k in ("named","new")}
    hand_delta["single"] = pct(r["single"],"hit")-pct(jr["joint"]["single"],"hit")
    strict = (share(b,"started")>=90 and b["coverage"]>=.90 and b["accuracy"] is not None and b["accuracy"]<=1.
              and b["stray"] is not None and b["stray"]<=.05 and u>=95 and share(b,"finished")>=90)
    out = dict(I=base(b) and u>=95,E=all(s["n"] and s["coverage3"]>=.90 for s in b["shapes"].values()),
               S=strict,A=share(b["angles"],"made")>=80,W=base(w) and share(w,"made")-share(z,"made")>=40,
               Qpen=share(q,"up")>=98,Qstill=share(q,"still")>=98,
               R=min(speech_delta.values())>=-5 and min(hand_delta.values())>=-3)
    if paired is not None:
        g = paired["bench"]
        out["L"] = (min(share(b,k)-share(g,k) for k in ("started","made"))>=-5
                    and b["coverage3"]>=g["coverage3"]-.05 and b["accuracy"] is not None
                    and g["accuracy"] is not None and b["accuracy"]<=g["accuracy"]+.3)
    return out,dict(**speech_delta,**hand_delta)


def render(prefix="D1",export=False,predictions=None):
    root = HERE/"results"
    folder = root/prefix
    all_rows = {}
    if predictions is None:
        predictions = dict(I=True,E=True,S=False,A=True,W=True,Qpen=True,Qstill=False,R=False,L=True,zigzag=True)
    lines = [f"{prefix}. CH3 world, one message, no guides. Decisions use unrounded values."]
    for seed in "123":
        for arm in "GC":
            name = arm+seed
            def result(stage):
                f = f"{prefix}_{name}_{stage}_result.json"
                if export:
                    save_json(folder/f,load_json(WORK/f))
                z = load_json(folder/f)
                assert z["name"]==name and z["stage"]==stage
                return z
            b,r,s = [result(stage) for stage in ("bench","retention","language")]
            assert b["meta"]==s["meta"]==r["meta"]
            if prefix=="D1":
                assert b["meta"]["updates"]==3200
            assert b["words"]["n"]==b["changed"]["n"]==448 and r["quiet"]["n"]==384
            jr,js = [load_json(root/"J1R"/f"J1R_{name}_{stage}_result.json") for stage in ("world","language")]
            for check in ("single_checksum","discrete_checksum"):
                assert r["earlier"][check]==jr[check]
            g = all_rows["G"+seed][0] if arm=="C" else None
            if g:
                assert g["meta"]["practice"]==b["meta"]["practice"]
                for k in ("total","trainable"):
                    assert abs(g["meta"][k]/b["meta"][k]-1.)<.01
            ok,delta = decisions(b,r,s,jr,js,g)
            per = b["bench"]["shapes"]
            worst = max(KINDS,key=lambda k: per[k]["accuracy"] if per[k]["accuracy"] is not None else float("inf"))
            ok["zigzag"] = worst=="zigzag"
            all_rows[name] = (b,r,s,ok,delta)
            if seed=="1":
                meta = b["meta"]
                lines.append(f"{arm}: {meta['trainable']} trained, {meta['total']} total weights, {meta['state']} state scalars.")
    lines.append("\nName  N    start  cov3    stray   made   pen up   cov1.5  error   finished  reserved angle   ack")
    def v(m,k):
        return f"{m[k]:.4f}" if m[k] is not None else "    NA"
    def f(x,k):
        return f"{x[k]}/{x['n']}"
    for name,(row,r,s,ok,delta) in all_rows.items():
        z = row["bench"]
        lines.append(f"{name}  {z['n']:4d}  {z['started']:4d}  {v(z,'coverage3')}  {v(z,'stray')}  {z['made']:4d}  "
                     f"{f(z['quiet'],'up'):9s}  {v(z,'coverage')}  {v(z,'accuracy')}   {z['finished']:4d} "
                     f"    {f(z['angles'],'made'):10s}   {z['ack'][0]}/{z['ack'][1]}")
    lines.append("\nBy shape. Median coverage at 3 px / median accuracy in px / started and made out of N")
    for k in KINDS:
        for arm in "CG":
            shapes = [all_rows[arm+j][0]["bench"]["shapes"][k] for j in "123"]
            lines.append(f"{k:10s} {arm}   "+"    ".join(
                f"{v(s,'coverage3')} / {v(s,'accuracy')} / {f(s,'made')}" for s in shapes))
    lines.append("\nWords only, default geometry. Starts and made out of 448. Blank chat out of 384.")
    lines.append("Run   starts   cov3    stray    made   wrong name   quiet pen   still   earlier changes M2 T1 solo named held")
    for name,(row,r,s,ok,delta) in all_rows.items():
        z = row["words"]
        lines.append(f"{name}   {z['started']:4d}   {v(z,'coverage3')}  {v(z,'stray')}  {z['made']:4d}    "
                     f"{row['changed']['made']:5d}     {r['quiet']['up']:6d}     {r['quiet']['still']:4d}   "
                     +" ".join(f"{delta[k]:+6.2f}" for k in ("M2","T1","single","named","new")))
    for arm in "CG":
        lines.append(f"\n{arm} per-seed verdicts, prediction checks")
        for k in all_rows[arm+"1"][3]:
            hits = [all_rows[arm+j][3][k] for j in "123"]
            pred = predictions.get(k)
            if isinstance(pred,dict):
                pred = pred[arm]
            result = ("RIGHT" if pred==all(hits) else "WRONG") if pred is not None else ""
            lines.append(f"{k:9s} {''.join('P' if q else 'F' for q in hits)}  "
                         f"{'PASS' if all(hits) else 'FAIL'}  {result}")
    text = "\n".join(line.rstrip() for line in lines)+"\n"
    if export:
        (folder/"digest.txt").write_text(text,encoding="utf-8",newline="\n")
    else:
        assert (folder/"digest.txt").read_text(encoding="utf-8")==text
    print(text)


if __name__=="__main__":
    render(export="--export" in sys.argv)
