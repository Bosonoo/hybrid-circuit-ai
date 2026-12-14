"""HC. Recount grades from all fourteen conditions plus their controls."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from lessons import WORK,HERE,save_json,load_json
from project_report import ORDER
from hc_panels import PANELS,N,SALT
from meaning_test import METHODS,MOTION,QUIET,B

HERE_HC = HERE/"results"/"HC"


def grade(row):
    def compare(q):
        return 100*q["sentence"]>=90*B and 100*q["spoken_pairs"]>=75*N
    def lost(earlier,now,what):
        return 100*(earlier[what]-now[what])
    def ordinary(k):
        return row[k]["normal"]["full"]
    def changed(k):
        return row[k]["change"]["full"]
    e = True
    for k in PANELS:
        for method in METHODS:
            x = row[k][method]
            m = x["analysis"]
            e &= all(v["max"]<=.001 for v in m["reconstruction"].values())
            if method=="normal":
                e &= (x["parity"]==2*(row[k]["length"]+4*(k=="T")))
                e &= all(v["max"]<=.001 for v in m["reverse"].values())
    verdict = dict(E=e,O=compare(ordinary("T")))
    for k in "DTXMW":
        y = changed(k)
        verdict[k] = compare(y) and lost(y,ordinary(k),"sentence")>=25*B
    verdict["M"] &= 100*changed("M")["first_half"]>=85*N
    t = changed("T")
    alt = row["T"]["change"]
    donor = alt["donor"]
    verdict["A"] = (e and verdict["T"] and 100*donor["sentence"]>=75*B and
                    lost(t,donor["original"],"sentence")>=50*B and lost(t,alt["erase"],"sentence")>=40*B)
    verdict["R"] = all(100*changed(k)["sentence"]>=90*B and
                       max(lost(ordinary(k),changed(k),key) for key in ("sentence","both"))<=3*B for k in "UP")
    verdict["J"] = (100*min(t["sentence"],t["held"])>=90*B and 100*t["both"]>=85*B
                    and 100*t["pairs"]>=75*N and lost(t,ordinary("T"),"both")>=25*B)
    verdict["Q"] = 100*t["quiet"]>=95*B
    return verdict


def counts(x,stable):
    assert x["n"]==B and 0<=x["first_half"]<=N and 0<=x["second_half"]<=N
    assert x["first_half"]+x["second_half"]==x["sentence"]<=x["finished"]<=B
    assert 0<=x["within_one"]<=x["held"]<=B
    assert max(0,x["held"]+x["sentence"]-B)<=x["both"]<=min(x["sentence"],x["held"])
    for single,pair in (("sentence","spoken_pairs"),("held","hold_pairs"),("both","pairs")):
        assert max(0,x[single]-N)<=x[pair]<=x[single]//2
    assert x["pairs"]<=min(x["spoken_pairs"],x["hold_pairs"])
    if not stable:
        assert x["sentence"]+x["opposite"]+x["neither"]==B


def validate(row,sample,name):
    def old(k):
        return load_json(HERE_HC.parent/"H1R"/f"H1R_{name}_{k}_result.json")
    prev = old("alias")
    assert row["name"]==name and row["meta"]==prev["meta"]
    assert row["weights"]==old("integrity")["model_hash"]
    assert row["motion"]==MOTION and row["quiet"]==QUIET
    assert row["salt"]==SALT and row["methods"]==METHODS
    assert prev["ended"]<=row["started"]<=row["ended"]
    assert len({row[k]["inputs"] for k in PANELS})==len(PANELS)
    for k,depth in PANELS.items():
        group = row[k]
        assert group["length"]==3*depth+{"M":5,"P":2}.get(k,3)
        for method in METHODS:
            x = group[method]
            assert x["ack_n"]==B*(group["length"]-2) and 0<=x["ack"]<=x["ack_n"]
            first = sample[k][method]
            left,right = [[s[0] for s in t] for t in first["statements"]]
            assert len(left)==len(right)==group["length"]-2
            if k!="P":
                assert sorted(left)==sorted(right) and left[-1]==right[-1]
            assert sum(a!=b for a,b in zip(left,right))==2
            assert (first["truth"][0][-1]==first["truth"][1][-1])==(k=="U")
            if k=="U":
                assert first["statements"]==sample["T"][method]["statements"]
            for which in (("full","donor","erase") if k=="T" else ("full",)):
                t = x[which]
                counts(t,k=="U")
                assert max(t["early_move"],t["early_ink"])<=B-t["quiet"]<=t["early_move"]+t["early_ink"]
                assert all(len(e["path"])==MOTION for e in first["turns"][which])
                if which=="donor":
                    a = t["original"]
                    counts(a,False)
                    assert a["sentence"]==t["opposite"] and t["sentence"]==a["opposite"]
                    assert t["held"]+a["held"]<=B
            if k!="P":
                assert set(x["analysis"]["aligned"])=={"key","value","strength"}


def report(export=False):
    lines = ["HC | Does reversing the order of identical statements reverse the answer?",
             "N ordinary. C changed write. 384 trials, 192 pairs. Old = opposite word, except U.",
             "First and second /192. On M only the first half requires the minority answer.",
             "Early move and ink include the spoken question. Ink = contact during reach.",
             "Run task mode said pairs first second old held  1px joint pairs quiet move ink | ink"]
    rows = {}
    for name in ORDER:
        def get(t):
            path = HERE_HC/f"HC_{name}_{t}.json"
            if export:
                save_json(path,load_json(WORK/path.name),compact=True)
            return load_json(path)
        row = get("result")
        validate(row,get("examples"),name)
        if name[0]=="G":
            ref = rows["C"+name[1]]
            assert ref["meta"]["practice"]==row["meta"]["practice"]
            assert all(abs(ref["meta"][k]/row["meta"][k]-1.)<.01 for k in ("trainable","total"))
            assert all(ref[k]["inputs"]==row[k]["inputs"] for k in PANELS)
        rows[name] = row
        for k in PANELS:
            for m in METHODS:
                t = row[k][m]["full"]
                fields = ("sentence","spoken_pairs","first_half","second_half","opposite","held",
                          "within_one","both","pairs","quiet","early_move","early_ink","contact")
                lines.append(f"{name}   {k}    {m[0].upper()} "+" ".join(f"{t.get(j,'-'):4}" for j in fields))
    lines += ["","T coupling exchange and erasure. Spoken and joint /384. Movement follows speech.",
              "Run mode donor own erase donor-joint own-joint erase-joint"]
    for name,row in rows.items():
        for m in METHODS:
            t = row["T"][m]
            controls = [t["donor"],t["donor"]["original"],t["erase"]]
            lines.append(f"{name}    {m[0].upper()}   "+" ".join(f"{y[j]:4}" for j in ("sentence","both") for y in controls))
    lines += ["","Measurement of actual write signals on T. Maximum absolute component differences.",
              "Recon and original reverse over all panels, P and M. Changed reverse M is median on T.",
              "Run recon  reverse  changed   | key value strength aligned max | normal partner M median and changed"]
    for name,row in rows.items():
        def largest(m,what):
            return max(v["max"] for k in PANELS for v in row[k][m]["analysis"][what].values())
        a,b = [row["T"][m]["analysis"] for m in METHODS]
        aligned = [a["aligned"][j]["max"] for j in ("key","value","strength")]
        values = [max(largest(m,"reconstruction") for m in METHODS),largest("normal","reverse"),
                  b["reverse"]["M"]["median"]]+aligned+[x["partner"]["M"]["median"] for x in (a,b)]
        lines.append(name+" "+" ".join(f"{v:9.3g}" for v in values))
    verdict = {k:grade(r) for k,r in rows.items()}
    lines += [""]
    for arm in "CG":
        for item in verdict[arm+"1"]:
            passed = [verdict[arm+i][item] for i in "123"]
            predicted = item in ("ED" if arm=="C" else "EDTMAR")
            lines.append(f"{arm} {item} "+"".join("P" if x else "F" for x in passed)+
                         (" PASS" if all(passed) else " FAIL")+(" RIGHT" if all(passed)==predicted else " WRONG"))
    path = HERE_HC/"digest.txt"
    content = "\n".join(lines)+"\n"
    if export:
        path.write_text(content,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==content
    print(content)


if __name__=="__main__":
    report("--export" in sys.argv)
