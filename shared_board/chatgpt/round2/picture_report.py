"""M1 verdicts from recorded contact-path scores, never from fit loss."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from joint_report import pct

MAIN = ["known","triple","new"]
ARMS = MAIN+["changed"]
EXPECTED = {"C":dict(I=True,P=True,N=True,Q=False,R=True,L=True),
            "G":dict(I=True,P=False,N=False,Q=False,R=True)}


def part(d,k="made"):
    return d[k]/d["n"]


def strokes(d):
    return (d["starts"]>=.90*d["strokes"]["n"] and d["coverage"]>=.90 and
            d["stray"]<=.10 and part(d["strokes"])>=.80)


def whole(d):
    return (part(d,"whole")>=.8 and min(v["coverage"] for v in d["by_kind"].values())>=.90 and
            min(part(d[k]) for k in ("first","last"))>=.80)


def earlier(folder,name,r,s):
    jr,js = [load_json(folder.parent/"J1R"/f"J1R_{name}_{stage}_result.json") for stage in ("world","language")]
    e = r["earlier"]
    for k in ("single_checksum","discrete_checksum"):
        assert e[k]==jr[k]
    speech = [s["speech"]["chat"][k]-js["joint"]["chat"][k] for k in ("M2","T1")]
    motor = [pct(e["single"],"hit")-pct(jr["joint"]["single"],"hit")]
    motor += [pct(e[k])-pct(jr[k]) for k in ("named","new")]
    return speech+motor


def verify(export=False,prefix="M1",expected=EXPECTED,retention=None):
    folder = HERE/"results"/prefix
    def get(f):
        if retention and f.endswith(("_language_result.json","_retention_result.json")):
            return load_json(folder.parent/retention/f.replace(prefix+"_",retention+"_",1))
        if export:
            save_json(folder/f,load_json(WORK/f))
        return load_json(folder/f)
    rows,decisions,change = {},{},{}
    lines = [prefix+" | A complete picture needs exactly twelve strokes, each started, covered and lifted.",
             "All numbers from results. Known = familiar triples. Triple = held. New = held triples and forms.",
             "Changed = one different noun in new. Original goal after the change is reported separately."]
    for a in "GC":
        for num in "123":
            name = a+num
            row,r,s = [get(f"{prefix}_{name}_{stage}_result.json") for stage in ("pictures","retention","language")]
            assert all(q["name"]==name and q["meta"]==row["meta"] for q in (row,r,s))
            assert row["meta"]["updates"]==4000
            for k in ARMS+["old"]:
                d = row[k]
                assert d["n"]==192 and d["strokes"]["n"]==2304
                assert sum(v["n"] for v in d["by_scene"].values())==192
            assert row["ordinary"]["n"]==384 and row["statements"]["n"]==192
            delta = change[name] = earlier(folder,name,r,s)
            rows[name] = row
            if a=="C":
                other = rows["G"+num]
                assert other["panels"]==row["panels"] and other["meta"]["practice"]==row["meta"]["practice"]
                for k in ("total","trainable"):
                    assert abs(row["meta"][k]/other["meta"][k]-1.)<.01
            if num=="1":
                m = row["meta"]
                lines.append(f"{a} parameters {m['total']} ({m['trainable']} trained), state {m['state']}")
            ok = dict(I=all(strokes(row[k]) for k in MAIN),P=all(whole(row[k]) for k in MAIN),
                      N=part(row["new"],"whole")-part(row["old"],"whole")>=.60 and
                      part(row["changed"],"whole")>=.80 and part(row["changed"]["unaffected"])>=.90,
                      Q=min(part(row["ordinary"],k) for k in ("up","still"))>=.98 and
                      part(row["statements"],"up")>=.95,
                      R=min(delta[:2])>=-5. and min(delta[2:])>=-3. and min(part(row[k],"ack") for k in ARMS)>=.90)
            if a=="C":
                ok["L"] = min(part(row[k],"whole")-part(other[k],"whole") for k in MAIN)>=-.05
            decisions[name] = ok
    order = [a+s for s in "123" for a in "CG"]
    lines.extend(["","Whole pictures /192. Changed goal, original goal, unchanged components /384.",
                  "Run  Known  Triple   New   Changed  Old  Unaffected   chat pen/motion quiet /384   comment pen up /192"])
    for name in order:
        r = rows[name]
        o = r["ordinary"]
        lines.append(name+"   "+" ".join(f"{r[k]['whole']:5d}" for k in ARMS+["old"])
                     +f"      {r['changed']['unaffected']['made']:4d}               {o['up']:3d} / {o['still']:3d}"
                     +f"                      {r['statements']['up']:3d}")
    lines.extend(["","Run  panel    start  made /2304   median coverage stray  least object   first last /576  12    ack /192"])
    for name in order:
        r = rows[name]
        for k in ARMS:
            d = r[k]
            worst = min(z["coverage"] for z in d["by_kind"].values())
            lines.append(f"{name}   {k:7s}   {d['starts']:4d}  {d['strokes']['made']:4d}           {d['coverage']:.4f}"
                         f"    {d['stray']:.4f}     {worst:.4f}       {d['first']['made']:3d}   {d['last']['made']:3d}"
                         f"       {d['twelve']:3d}   {d['ack']:3d}")
    lines.append("\nPointing calibration and changes on earlier panels in points. M2 T1 single named and held")
    for name in order:
        lines.append(f"{name}  {rows[name]['meta']['calibration']:+.6f}   "+"  ".join(f"{v:+.2f}" for v in change[name]))
    lines.append("")
    for a,forecast in expected.items():
        for k,pred in forecast.items():
            ok = [decisions[a+s][k] for s in "123"]
            lines.append(f"{a} {k} {''.join('P' if b else 'F' for b in ok)}  "
                         f"{'PASS' if all(ok) else 'FAIL'}  {'RIGHT' if all(ok)==pred else 'WRONG'}")
    text = "\n".join(lines)+"\n"
    file = folder/"digest.txt"
    if export:
        file.write_text(text,encoding="utf-8",newline="\n")
        for name in order:
            e = load_json(WORK/f"{prefix}_{name}_pictures_examples.json")
            assert len(e["all_first"])==16
            assert e["all_first"][0]==e["new"]
            save_json(folder/f"{name}_first.json",e["all_first"],compact=True)
    else:
        assert file.read_text(encoding="utf-8")==text
    for s in "123":
        c,g = [load_json(folder/f"{a+s}_first.json") for a in "CG"]
        assert len(c)==len(g)==16
        for u,v in zip(c,g):
            assert u["request"]==v["request"]
            for path in u["strokes"]+v["strokes"]:
                assert len(path["points"])==path["lift"]-path["tick"]
                assert all(0.<=x<=127. and 0.<=y<=127. for x,y in path["points"])
    print(text)


if __name__=="__main__":
    verify("--export" in sys.argv)
