"""HV. Check original results, algebra and words before interpreting a direction."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from project_report import ORDER
from separate_report import book,TAGS,B

ROOT = HERE/"results"/"HV"
SIGNALS = ("original","projected","value")


def verify(x,base,original,plotted):
    assert x["panel"]==base["panel"]
    assert all(x["ordinary"][k]==base["normal"][k] for k in x["ordinary"])
    assert x["maximum_error"]<=1.e-5
    for key,old in (("original",original),("projected",plotted),("value",original)):
        r = x[key]
        y = old["analysis"]["two_meanings"]["value_dot" if key=="value" else "key_dot"]
        assert all(abs(r["dot"][k]-y[k])<=1.e-5 for k in ("median","mean"))
        assert r["norm"]["n"]==2*B and r["cos"]["n"]==r["dot"]["n"]==B
        assert r["cos"]["high"]<=1.000001 and r["cos"]["low"]>=-1.000001
        assert 0<=r["norm"]["zeros"]<=2*r["zero"]
    for k in ("source","meaning"):
        assert all(p["n"]==2*B for p in x[k].values())
        assert abs(sum(p["mean"] for p in x[k].values())-1.)<=1.e-5
    assert x["n"]==2*B and 0<=x["correct"]<=min(x["source"]["left"]["strong"],x["meaning"]["right"]["strong"])
    assert x["correct"]+x["swapped"]<=x["n"]


def recount(rows,tag,arm):
    # Same B and I as HCR but with actual cosine and its low-match test.
    passed = dict(E=True,N=True,P=True,B=True,I=True)
    previous = dict(B=True,I=True)
    seen = old_seen = False
    for i in "123":
        r,data = rows[arm+i]
        x = r[tag]
        b,marks,old_low = data[tag]
        live = b["T"]
        verify(x,live,live["normal"],live["both"])
        passed["N"] &= all(x[k]["norm"]["low"]>=.9999 and x[k]["norm"]["high"]<=1.0001 for k in SIGNALS)
        passed["P"] &= 10*x["correct"]>=9*x["n"]
        a,t = [x[k]["cos"]["median"] for k in ("original","projected")]
        low = a<.75
        seen |= low
        old_seen |= old_low
        this = marks["E"] and t>=.90 and (not low or t-a>=.25)
        passed["B"] &= this
        get = lambda m:live[m]["full"]["sentence"]
        diff = 100*(get("both")-max(get("change"),get("project")))
        passed["I"] &= marks["E"] and marks["T"] and ((this and diff>=25*B) if low else diff>=-3*B)
        previous["B"] &= marks["B"]
        previous["I"] &= marks["I"]
    previous["I"] &= old_seen
    passed["I"] &= seen
    return passed,previous


def report(export=False):
    logs = ["HV | T, matched statements. Observations /768 include both orders of 192 pairs.",
            "The 384 distinct definitions per row each occur twice. No independence assumed.",
            "Initial and projected address median dot and cosine. Minimum length for address, projected and value.",
            "Then largest |cosine - dot| for any of the three, count zero directions and reconstruction error."]
    rows = {}
    for name in ORDER:
        file = ROOT/f"HV_{name}_result.json"
        if export:
            save_json(file,load_json(WORK/file.name))
        r = load_json(file)
        old = load_json(ROOT.parent/"HCR"/f"HCR_{name}_result.json")
        assert r["name"]==name and r["meta"]==old["meta"] and r["model_hash"]==old["model_hash"]
        assert old["ended"]<=r["started"]<=r["ended"]
        history = book(name,False)
        if name[0]=="G":
            ref = rows["C"+name[1]][0]
            assert r["meta"]["practice"]==ref["meta"]["practice"]
            assert all(abs(r["meta"][k]/ref["meta"][k]-1.)<.01 for k in ("total","trainable"))
            assert all(r[k]["panel"]==ref[k]["panel"] for k in TAGS)
        rows[name] = r,history
        for tag in TAGS:
            x = r[tag]
            values = [x[k][j]["median"] for k in SIGNALS[:2] for j in ("dot","cos")]
            values += [x[k]["norm"]["low"] for k in SIGNALS]
            values.append(max(x[k]["gap"]["high"] for k in SIGNALS))
            zero = sum(x[k]["norm"]["zeros"] for k in SIGNALS)
            logs.append(f"{name} {tag} "+" ".join(f"{y:.7f}" for y in values)+f" {zero} {x['maximum_error']:.7g}")
    logs += ["","Average weights on the source, meaning and other tokens, for each head.",
             "Counts above .80 out of 768 on the source in the first head, meaning in second, both, and swapped."]
    for name,(r,_) in rows.items():
        for tag in TAGS:
            x = r[tag]
            pooled = [x[k][j]["mean"] for k in ("source","meaning") for j in ("left","right","rest")]
            counts = [x["source"]["left"]["strong"],x["meaning"]["right"]["strong"],x["correct"],x["swapped"]]
            logs.append(f"{name} {tag} "+" ".join(f"{v:.4f}" for v in pooled)+" "+" ".join(map(str,counts)))
    logs += [""]
    for a in "CG":
        scores = [recount(rows,tag,a) for tag in TAGS]
        for g in "ENP":
            ok = all(v[g] for v,_ in scores)
            logs.append(f"{a} {g} "+("PASS" if ok else "FAIL")+(" RIGHT" if ok==(g=="E" or a=="G") else " WRONG"))
        for g in ("B","I"):
            new = all(v[g] for v,_ in scores)
            prior = all(v[g] for _,v in scores)
            logs.append(f"{a} HCR {g} dot {prior} cosine {new} "+("RIGHT" if new==prior else "WRONG"))
    special = all(rows["C1"][0][tag]["meaning"]["right"]["strong"]<B for tag in TAGS)
    logs.append("C1 value prediction, descriptive only. "+("RIGHT" if special else "WRONG"))
    path = ROOT/"digest.txt"
    body = "\n".join(logs)+"\n"
    if export:
        path.write_text(body,encoding="utf-8",newline="\n")
    assert body==path.read_text(encoding="utf-8")
    print(body)


if __name__=="__main__":
    report("--export" in sys.argv)
