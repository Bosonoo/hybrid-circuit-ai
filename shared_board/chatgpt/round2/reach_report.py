"""HD. Independent re-count of the target, movement and intervention tests."""
import argparse
import statistics
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from project_report import ORDER

N = 384
EXPECT = {a:dict(P=True,M=False,H=a=="C",V=False) for a in "CG"}


def count(x):
    assert len(x)==N and set(x)<=set("01")
    return x.count("1")


def paired(a,b):
    assert len(a)==len(b)==N
    x = [p==q=="1" for p,q in zip(a,b)]
    return sum(x),sum(p and q for p,q in zip(x[:N//2],x[N//2:]))


def grade(rows):
    assert len(rows)==3
    def low(z):
        return count(z["F"]["held"])<.8*N
    def rise(k):
        return any(map(low,rows)) and all(count(z[k]["held"])-count(z["F"]["held"])>=.2*N
                                           for z in rows if low(z))
    return dict(P=all(count(z["accurate"])>=.9*N and count(z["closest"])>=.95*N for z in rows),
                M=rise("M"),H=all(count(z["H"]["held"])>=.9*N for z in rows),V=rise("V"))


def report(export):
    folder = HERE/"results"/"HD"
    records = {}
    lines = ["HD | Fresh six links. Held = last ten positions within 1.5 pixels. 384 trials /192 pairs.",
             "Nearest means the point selected before moving is closest to the right spot.",
             "Accurate means selected within 1.5 px. Distances are medians in pixels.",
             "Run    say   nearest  accurate  aim error  early move ink   ack cmd    ack statements /6912"]
    for name in ORDER:
        def get(k):
            p = folder/f"HD_{name}_{k}.json"
            if export:
                save_json(p,load_json(WORK/p.name),compact=k=="examples")
            return load_json(p)
        z = get("result")
        reference = load_json(HERE/"results"/"H1R"/f"H1R_{name}_alias_result.json")
        assert z["parity"] and z["meta"]==reference["meta"] and z["inputs"]!=reference["S"]["inputs"]
        assert z["name"]==name and z["salt"]==924319 and z["n"]==N and z["started"]<=z["ended"]
        if name[0]=="G":
            other = records["C"+name[1]]
            assert z["inputs"]==other["inputs"] and z["meta"]["practice"]==other["meta"]["practice"]
            assert all(abs(z["meta"][k]/other["meta"][k]-1)<.01 for k in ("total","trainable"))
        e = get("examples")
        assert len(e)==2 and e[0]["story"][-2:]==e[1]["story"][-2:]
        assert e[0]["desired"]!=e[1]["desired"] and e[0]["centre"]==e[1]["centre"]
        assert all(len(x["path"])==7 and len(x["story"])==20 for x in e)
        for r in e:
            assert all(len(r["moves"][k])==150 for k in "FMHV")
        assert 0<=z["acknowledgements"]<=N*18 and len(z["distance"])==N
        assert count(z["accurate"])<=count(z["closest"])
        pre = [count(z[k]) for k in ("ask","closest","accurate","early","early_ink","request")]
        lines.append(f"{name}   {pre[0]:4}    {pre[1]:4}     {pre[2]:4}     {statistics.median(z['distance']):7.4f}"
                     f"       {pre[3]:4} {pre[4]:4}     {pre[5]:4}        {z['acknowledgements']:5}")
        records[name] = z
    lines.extend(["","F unaltered. M reset motion. H given location. V remove grey competition.",
                  "Median final error in px. Late means movement during the final ten ticks.",
                  "Run   held   strict   touch   joint   pairs    move    late   ink    error"])
    for name in ORDER:
        z = records[name]
        for k in "FMHV":
            data = z[k]
            v = [count(data[m]) for m in ("held","strict","touch","move","late","ink")]
            assert v[1]<=v[0]<=v[2] and v[4]<=v[3] and len(data["error"])==N
            assert all(t>=0 and (hit=="0" or t<=1.50001) for hit,t in zip(data["held"],data["error"]))
            total,pairs = paired(z["ask"],data["held"])
            counts = [*v[:3],total,pairs,*v[3:]]
            lines.append(f"{name} {k} "+" ".join(f"{n:6d}" for n in counts)+f"   {statistics.median(data['error']):7.4f}")
    for a,expected in EXPECT.items():
        zs = [records[a+i] for i in "123"]
        lines.append(a+" below 80% held on F  "+", ".join(z["name"] for z in zs if count(z["F"]["held"])<.8*N))
        for k,x in grade(zs).items():
            lines.append(a+" "+k+(" PASS" if x else " FAIL")+(" RIGHT" if x==expected[k] else " WRONG"))
    text = "\n".join(x.rstrip() for x in lines)+"\n"
    p = folder/"digest.txt"
    if export:
        p.write_text(text,encoding="utf-8",newline="\n")
    assert text==p.read_text(encoding="utf-8")
    print(text)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    report(ap.parse_args().export)
