"""IX. Audit the replay against the original continuous run."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from project_report import ORDER

POINTS = ("correction","favourite","named","chat","picture","dog","matrices","feedback")
CHANGES = ("intact","page","volts","rest")


def grades(x):
    assert x["n"]==128 and len(x["first"])==14
    for k in POINTS:
        z = x["language"][k]
        assert min(z[t] for t in ("correct","requested","other"))>=0
        assert sum(z[t] for t in ("correct","requested","other"))==128
    for k in CHANGES:
        h = x["hand"][k]
        assert 0<=h["whole"]<=h["twelve"]<=128 and 0<=h["starts"]<=1536
        assert 0<=h["both"]<=min(h["sentence"],h["whole"])<=128 and 0<=h["no_ink"]<=128
    assert x["hand"]["rest"]["max_px"]==0 and x["language"]["matrices"]["drift"]==0
    assert x["hand"]["intact"]["sentence"]==x["summary"]
    assert x["language"]["dog"]["correct"]==x["exact_colour"]
    a,b,c = (x["language"][k]["correct"] for k in ("correction","dog","matrices"))
    i,j,r = (x["hand"][k]["whole"] for k in ("intact","page","rest"))
    return dict(K=a>=.85*128 and a-b>=32 and c-b>=32,P=r>=.80*128 and j-i>=32)


def verify(export=False):
    root = HERE/"results"/"IX"
    lines = ["IX | 128 continuing histories, then a new 128. Each intervention occurs on an independent copy.",
             "U language and summary must first reproduce the original U inputs and counts. The same 6 models.",
             "Exact final colour in independent branches after each event. Wrong = gives the colour named",
             "in the last pointing request. Restore one variable group at a time just before the final question.",
             "Run set    told   reach   named   chat    art    dog  wrong   restore matrices    feedback"]
    table = {}
    for name in ORDER:
        f = f"IX_{name}_result.json"
        if export:
            save_json(root/f,load_json(WORK/f))
        x = load_json(root/f)
        y = load_json(root.parent/"I1"/f"I1_{name}_sequence_result.json")
        assert x["meta"]==y["meta"] and name==x["name"]==y["name"]
        assert all(x["U"][k]==y[k] for k in ("panels","summary","exact_name","exact_colour"))
        assert (x["U"]["salt"],x["fresh"]["salt"])==(31322,761942)
        assert x["U"]["panels"]!=x["fresh"]["panels"]
        table[name] = x
        for k in ("U","fresh"):
            row = x[k]
            if name[0]=="G":
                assert row["panels"]==table["C"+name[1]][k]["panels"]
            g = row["language"]
            nums = "  ".join(f"{g[i]['correct']:5d}" for i in POINTS[:6])
            lines.append(f"{name}  {k:5s} {nums}  {g['dog']['requested']:5d}          "
                         f"{g['matrices']['correct']:5d}        {g['feedback']['correct']:5d}")
    lines.extend(["","Blank W1 pen. Same start for all branches. Volts clears feedback and command, rest clears everything.",
                  "Each condition gives whole/128, earlier false ink calls /128 histories, and max planned shift in px.",
                  "Run set       intact            page             volts            rest          prior page norm (median)"])
    for name,x in table.items():
        for k in ("U","fresh"):
            row = x[k]
            nums = "   ".join(f"{v['whole']:3d} {128-v['no_ink']:3d} {v['max_px']:6.2f}" for v in
                              (row["hand"][i] for i in CHANGES))
            lines.append(f"{name}  {k:5s}   {nums}             {row['old_page']:.5f}")
    lines.append("\nU then fresh. Decisions across both.")
    for a in "CG":
        for target in ("K","P"):
            scores = [all(grades(table[a+i][k])[target] for k in ("U","fresh")) for i in "123"]
            flags = ["".join("P" if grades(table[a+i][k])[target] else "F" for i in "123") for k in ("U","fresh")]
            expected = a=="C" or target=="K"
            lines.append(f"{a} {target}  {' '.join(flags)}  "+("PASS" if all(scores) else "FAIL")+
                         (" RIGHT" if all(scores)==expected else " WRONG"))
    text = "\n".join(lines)+"\n"
    path = root/"digest.txt"
    if export:
        path.write_text(text,encoding="utf-8",newline="\n")
    else:
        assert text==path.read_text(encoding="utf-8")
    print(text)


if __name__=="__main__":
    verify("--export" in sys.argv)
