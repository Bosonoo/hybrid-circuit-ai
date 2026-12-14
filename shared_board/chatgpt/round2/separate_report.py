"""HCR. Two independent changes, each crossed with the other on both samples."""
import sys
from pathlib import Path
import hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))

import meaning_report as hc
from lessons import HERE,WORK,load_json,save_json
from separate_test import CONDITIONS,FLOOR,SALT,FRESH,PANELS,B,N,QUIET,MOTION

ROOT = HERE/"results"/"HCR"
TAGS = ("first","fresh")
EXPECTED = dict(C="EDBTMAR",G="EDBTXMARV")
LOCK = ("6ee42ff614c64f7129e106da","8248f179922e0c9aef025e98","fe696bac3d0a3f2cc77684df")


def book(name,export):
    def take(t,folder=ROOT,tag="HCR"):
        path = folder/f"{tag}_{name}_{t}.json"
        if export and tag=="HCR":
            save_json(path,load_json(WORK/path.name),compact=True)
        return load_json(path)
    prev,examples = [take(k,hc.HERE_HC,"HC") for k in ("result","examples")]
    src,ex = [take(k) for k in ("result","examples")]
    assert prev["meta"]==src["meta"] and src["name"]==name
    assert src["model_hash"]==prev["weights"]
    assert src["salts"]==[SALT,FRESH] and src["floor"]==FLOOR
    assert src["quiet"]==QUIET and src["motion"]==MOTION
    assert prev["ended"]<=src["started"]<=src["ended"]
    result = {}
    for tag in TAGS:
        block,proof = src[tag],ex[tag]
        for k in PANELS:
            current = block[k]
            assert current["length"]==prev[k]["length"]
            if tag=="first":
                assert current["panel"]==prev[k]["inputs"]
                assert all(m not in current for m in ("normal","change"))
                for m in ("normal","change"):
                    current[m] = prev[k][m]
                    proof[k][m] = examples[k][m]
            else:
                assert current["panel"]!=prev[k]["inputs"]
            for mode in CONDITIONS:
                original = proof[k]["normal"]
                other = proof[k][mode]
                assert original["truth"]==other["truth"]
                prompts = lambda q:[[v[0] for v in part] for part in q["statements"]]
                assert prompts(original)==prompts(other)
                for items in other["turns"].values():
                    for ref,item in zip(original["turns"]["full"],items):
                        assert all(ref[col]==item[col] for col in ("question","move","xy"))
        if tag=="fresh":
            h = hashlib.sha256("".join(block[k]["panel"] for k in PANELS).encode()).hexdigest()
            assert h[:24]==LOCK[int(name[1])-1]
        # Validate all four conditions with the established HC checks.
        def compare(left,right):
            pair = dict(prev)
            pair["started"],pair["ended"] = src["started"],src["ended"]
            first = {}
            for k in PANELS:
                x = block[k]
                pair[k] = dict(inputs=x["panel"],length=x["length"],normal=x[left],change=x[right])
                first[k] = dict(normal=proof[k][left],change=proof[k][right])
            hc.validate(pair,first,name)
            return hc.grade(pair)
        plain = compare("normal","change")
        projected = compare("project","both")
        marks = compare("normal","both")
        marks["E"] &= plain["E"] and projected["E"]
        marks["A"] &= marks["E"]
        one = block["T"]["both"]["one"]
        hc.counts(one,False)
        live = block["T"]
        full = live["both"]["full"]
        assert one['n']==full['n']==B
        assert live['both']['before']==live['both']['after'] and len(live['both']['before'])==32
        a,b = [live[m]["analysis"]["two_meanings"]["key_dot"]["median"] for m in ("normal","both")]
        low = a<.75
        marks["B"] = marks["E"] and b>=.90 and (not low or b-a>=.25)
        gain = 100*(full["sentence"]-max(live[m]["full"]["sentence"] for m in ("project","change")))
        marks["I"] = marks["E"] and marks["T"] and (marks["B"] and gain>=25*B if low else gain>=-3*B)
        marks["V"] = marks["E"] and marks["T"] and 100*(full["sentence"]-one["sentence"])>=30*B
        result[tag] = (block,marks,low)
    return result


def report(export=False):
    rows = {}
    lines = ["HCR | Original HC inputs and disjoint new stories. Every row 384 histories and 192 pairs.",
             "Four settings in order. Normal, extra gain, projection, both.",
             "Said, joint in those settings. Last fields show BOTH only. First /192 is minority on M.",
             "Model   task        said                joint             first pairs-s pairs-j held 1px quiet"]
    for name in hc.ORDER:
        r = book(name,export)
        for tag,(x,d,low) in r.items():
            if name[0]=="G":
                ref = rows["C"+name[1]][tag][0]
                assert all(x[k]["panel"]==ref[k]["panel"] for k in PANELS)
            for k in PANELS:
                allfour = [x[k][m]["full"] for m in CONDITIONS]
                fields = [s[j] for j in ("sentence","both") for s in allfour]
                fields += [allfour[-1][j] for j in ("first_half","spoken_pairs","pairs","held","within_one","quiet")]
                lines.append(f"{name} {tag} {k} "+" ".join(f"{n:4}" for n in fields))
        rows[name] = r
    lines += ["","T | Address cosine median before and after, two gains over each isolated change,",
              "spoken and joint with one read and twelve. Spoken donor, own, erased. All counts /384."]
    for name,r in rows.items():
        for tag,(block,marks,low) in r.items():
            x = block["T"]
            t = x["both"]
            a,b = [x[m]["analysis"]["two_meanings"]["key_dot"]["median"] for m in ("normal","both")]
            gains = [t["full"]["sentence"]-x[m]["full"]["sentence"] for m in ("change","project")]
            n = [t[q][p] for q in ("one","full") for p in ("sentence","both")]
            n.extend(v["sentence"] for v in (t["donor"],t["donor"]["original"],t["erase"]))
            lines.append(f"{name} {tag} {a:.4f} {b:.4f} "+" ".join(f"{v:4}" for v in gains+n))
    lines += ["","Pass on each of three seeds in each sample. I also needs a low-similarity seed."]
    for arm in "CG":
        for item in rows["C1"]["first"][1]:
            codes = []
            decision = True
            for tag in TAGS:
                values = [rows[arm+i][tag] for i in "123"]
                passes = [d[item] for x,d,low in values]
                codes.append("".join("P" if b else "F" for b in passes))
                if item=="I" and not any(low for x,d,low in values):
                    codes[-1] += "*"
                    decision = False
                decision &= all(passes)
            lines.append(f"{arm} {item} "+" ".join(codes)+(" PASS" if decision else " FAIL")+
                         (" RIGHT" if decision==(item in EXPECTED[arm]) else " WRONG"))
    file = ROOT/"digest.txt"
    body = "\n".join(lines)+"\n"
    if export:
        file.write_text(body,encoding="utf-8",newline="\n")
    assert file.read_text(encoding="utf-8")==body
    print(body)


if __name__=="__main__":
    report("--export" in sys.argv)
