"""Verify W1 against both histories, the original grades and the transfer."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,HERE,load_json,save_json
from joint_report import pct

EXPECT = {arm:dict(D=True,C=False,N=False,L=False,A=False,Q=arm=="C",R=False) for arm in "CG"}
SIDES = ("_yes","_no")
LABELS = ["D"]+[k+i for k in ("C","N","L","A","original") for i in SIDES]
ORDER = [arm+s for s in "123" for arm in "CG"]


def retain(folder,name,motor,speech,pictures):
    def data(k,stage):
        return load_json(folder.parent/k/f"{k}_{name}_{stage}_result.json")
    prior = data("M1R","pictures")
    old = data("M1R","language")["speech"]["chat"]
    jr = data("J1R","world")
    assert pictures["panels"]==prior["panels"]
    assert all(motor[k]==jr[k] for k in ("single_checksum","discrete_checksum"))
    change = [pct(pictures["new"],k)-pct(prior["new"],k) for k in ("whole","ack")]
    change += [speech["chat"][k]-old[k] for k in ("M2","T1")]
    change += [pct(motor["single"],"hit")-pct(jr["joint"]["single"],"hit")]
    change += [pct(motor[k])-pct(jr[k]) for k in ("named","new")]
    return change


def grade(row,speech,pictures,delta):
    def passes(key,minimum=85):
        x = row[key]
        return pct(x,"sentence")>=minimum and pct(x,"whole")>=80 and pct(x,"both")>=80
    flags = dict(D=passes("D",90))
    for k in "CNL":
        flags[k] = all(passes(k+suffix) for suffix in SIDES) and row[k+"_pairs"]>=.70*192
    flags["A"] = flags["C"] and all(
        pct(row["A"+s],"both")>=70 and pct(row["C"+s],"both")-pct(row["original"+s],"both")>=50
        for s in SIDES)
    flags["Q"] = (min(pct(row[k],"no_ink") for k in ("D","C_yes","C_no"))>=98 and
                  pct(pictures["ordinary"],"up")>=98 and pct(pictures["statements"],"up")>=95)
    flags["R"] = (min(delta[:2])>=-5 and min(delta[2:])>=-3 and
                  pct(pictures["new"],"whole")>=80 and speech["chat"]["T1"]>=50)
    return flags


def verify(export=False,prefix="W1",expect=EXPECT,steps=4800,retain_from=None):
    folder = HERE/"results"/prefix
    def read(name,stage):
        root = prefix if stage=="sessions" or not retain_from else retain_from
        f = f"{root}_{name}_{stage}_result.json"
        if export and root==prefix:
            save_json(folder/f,load_json(WORK/f))
        return load_json(folder.parent/root/f)
    lines = [prefix+" | Updates to a picture held in mind. 192 conversations per branch per seed.",
             "yes / no = initial item present / absent. A graded against the donor. Original = recipient goal.",
             "Pair = both histories got both the exact sentence and all 12 strokes right.",
             "All counts from saved results. A must pass in each direction. A also requires C."]
    out,r,examples = {},{},{}
    for name in ORDER:
        x,b,m,s = [read(name,stage) for stage in ("sessions","pictures","retention","language")]
        assert all(row["name"]==name and row["meta"]==x["meta"] for row in (x,b,m,s))
        assert x["meta"]["updates"]==steps
        r[name] = x
        if name[0]=="G":
            c = r["C"+name[1]]
            assert x["panels"]==c["panels"] and x["meta"]["practice"]==c["meta"]["practice"]
            for k in ("total","trainable"):
                if x["meta"][k]==c["meta"][k]==0:
                    continue  # verification-only assembly
                assert abs(x["meta"][k]/c["meta"][k]-1.)<.01
        if name[1]=="1":
            a = x["meta"]
            lines.append(f"{name[0]} {a['total']} parameters ({a['trainable']} trained), {a['state']} state values")
        for k in LABELS:
            q = x[k]
            assert q["n"]==192 and q["strokes"]["n"]==2304
            assert 0<=q["both"]<=min(q["whole"],q["sentence"])<=192
            assert len(q["by_scene"])==16 and all(v["n"]==12 for v in q["by_scene"].values())
            assert sum(v["made"] for v in q["by_scene"].values())==q["whole"]
            if k[0] in "CNLA":
                assert 0<=x[k[0]+"_pairs"]<=q["both"]
        q = s["speech"]
        delta = retain(folder,name,m["earlier"],q,b)
        out[name] = grade(x,q,b,delta),delta,q,b
        file = folder/f"{name}_first.json"
        if export:
            first = load_json(WORK/f"{prefix}_{name}_sessions_examples.json")
            save_json(file,first,compact=True)
        first = examples[name] = load_json(file)
        for k in ("D","C_yes","C_no","N_yes","N_no","L_yes","L_no","A_yes","A_no"):
            e = first[k]
            assert e["target"]==x[k]["expected"] and e["dialogue"][-2][1]==x[k]["actual"]
            assert all(z["lift"]-z["tick"]==len(z["points"]) for z in e["first"]["strokes"])
            if name[0]=="G":
                assert [q for q,a in e["dialogue"]]==[q for q,a in examples["C"+name[1]][k]["dialogue"]]
        for side,other in zip(SIDES,SIDES[::-1]):
            assert first["C"+side]["target"]==first["A"+other]["target"]
            assert first["C"+side]["dialogue"][:-2]==first["A"+side]["dialogue"][:-2]
    lines.append("\nRun panel            said  whole  both   no ink   pair")
    for name in ORDER:
        for k in LABELS:
            x = r[name]
            d = x[k]
            pair = str(x[k[0]+"_pairs"]) if k.endswith("_yes") and not k.startswith("original") else ""
            lines.append(f"{name}  {k:15s}   {d['sentence']:3d}    {d['whole']:3d}   {d['both']:3d}      {d['no_ink']:3d}   {pair:>4s}")
    lines.append("\nEarlier panels. Picture and acknowledgement /192, quiet chat /384, comments /192.")
    lines.append("Run  made  ack chat comments  M2%   T1%   8/8 familiar and blind /128   changes in points (made ack M2 T1 single named new)")
    for name in ORDER:
        flags,delta,s,b = out[name]
        lines.append(f"{name}   {b['new']['whole']:3d}  {b['new']['ack']:3d}  {b['ordinary']['up']:3d}     {b['statements']['up']:3d}  "
                     f"{s['chat']['M2']:6.2f} {s['chat']['T1']:6.2f}         {s['familiar']['all8']:3d}       {s['blind']['all8']:3d}            "
                     +" ".join(f"{v:+.2f}" for v in delta))
    if expect:
        lines.append("")
    for arm,pred in expect.items():
        for k,val in pred.items():
            ok = [out[arm+i][0][k] for i in "123"]
            lines.append(f"{arm} {k}  {''.join('P' if a else 'F' for a in ok)}  "
                         f"{'PASS' if all(ok) else 'FAIL'}  {'RIGHT' if all(ok)==val else 'WRONG'}")
    digest = "\n".join(line.rstrip() for line in lines)+"\n"
    if export:
        (folder/"digest.txt").write_text(digest,encoding="utf-8",newline="\n")
    else:
        assert digest==(folder/"digest.txt").read_text(encoding="utf-8")
    print(digest)


if __name__=="__main__":
    verify("--export" in sys.argv)
