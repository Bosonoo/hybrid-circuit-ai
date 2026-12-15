"""DPA. Count whole utterances and isolate legal changes without repairing any output."""
from collections import Counter
from pathlib import Path
import argparse
import math
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from picture_compare import (w,material,Codec,ORDER,TITLES,COUNT,EDITS,
                             ORIGINAL,CONDITIONS)
from world_report import validate_answers

TARGET = HERE/"results"/"DPA"
LEGAL = {w.strokes(p)+"\n":p for p in w.PICTURES}
assert len(LEGAL)==64


def words(p):
    return "Your picture is "+w.words(p)+".\n"


def draw(p):
    return w.strokes(p)+"\n"


def classify(stats,p,expected,replay):
    stats["start"] += replay[:1]==expected[:1]
    stats["length"] += (len(replay)==len(expected) and replay.endswith("\n")
                        and set(replay[:-1])<=set(w.STEPS))
    if replay==expected:
        return
    if replay not in LEGAL:
        stats["invalid"] += 1
        return
    stats["legal"] += 1
    dif = [u for u,x,y in zip(("size","shape","way"),p,LEGAL[replay]) if x!=y]
    assert 1<=len(dif)<=3
    stats[dif[0] if len(dif)==1 else "multiple"] += 1


def measure(rows,actual,indices):
    total = Counter()
    tests = {k:Counter() for k in EDITS}
    for i in indices:
        target,_,_ = rows[i][0]
        p = words(target)
        goal = draw(target)
        said,recall,named = actual["actual"][3*i:3*i+3]
        right = recall==goal
        total.update(n=1,word=said==p,draw=right,direct=named==goal,split=said==p and not right)
        total.update(named_rescue=named==goal and not right,named_spoil=named!=goal and right)
        trio = all(actual[k][3*i+1]==draw(rows[i][j][0]) for j,k in enumerate(TITLES) if j)
        total.update(three=trio,gap=trio and not right)
        classify(total,target,goal,recall)
        for mode,t in tests.items():
            a,b = actual[mode][2*i:2*i+2]
            ok = b==goal
            t.update(word=a==p,draw=ok,same_word=a==said,same_draw=b==recall,
                     word_rescue=a==p and said!=p,word_spoil=a!=p and said==p,
                     rescue=ok and not right,spoil=not ok and right)
            classify(t,target,goal,b)
    for item in (total,*tests.values()):
        assert item["legal"]+item["invalid"]+item["draw"]==total["n"]
        assert item["legal"]==sum(item[k] for k in ("size","shape","way","multiple"))
    for item in tests.values():
        assert total["draw"]+item["rescue"]-item["spoil"]==item["draw"]
        assert total["word"]+item["word_rescue"]-item["word_spoil"]==item["word"]
    return total,tests


def validate(data,panel,c,live):
    assert panel["inputs"]==data["inputs"]
    assert set(data["answers"])==set(TITLES)|set(EDITS)
    assert len(data["states"])==COUNT//8
    assert all(re.fullmatch("[0-9a-f]{32}",v) for v in data["states"])
    assert all(math.isfinite(data[k]) and data[k]>=0 for k in ("before","after","difference"))
    assert data["after"]<=3*data["before"]+1.e-8
    answers = {k:validate_answers(v,c,COUNT*(3 if k in TITLES else 2))
               for k,v in data["answers"].items()}
    if not live:
        assert answers["S"]==answers["V"]
        assert answers["M"]==[s for j,s in enumerate(answers["D"]) if j%3!=2]
    total = measure(panel["rows"],answers,range(COUNT))
    rows = [measure(panel["rows"],answers,range(16*i,16*i+16)) for i in range(8)]
    assert sum((x[0] for x in rows),Counter())==total[0]
    assert all(sum((x[1][k] for x in rows),Counter())==total[1][k] for k in EDITS)
    return total,rows


def grade(results):
    def one(delay):
        h,x = results["H"+delay]
        p,y = results["P"+delay]
        assert h["n"]==p["n"]==COUNT
        def good(k):
            return min(row[k][field] for row in (x,y) for field in ("word","draw"))>=.75*COUNT
        f = min(p["word"],p["draw"],p["direct"])>=.95*COUNT and h["three"]>=.90*COUNT
        s = f and good("S") and x["S"]["draw"]-x["A"]["draw"]>=.20*COUNT
        m = s and all(abs(x["S"][k]-x["M"][k])<=.05*COUNT for k in ("word","draw"))
        return dict(F=f,W=h["word"]>=.9*COUNT and h["split"]>=.1*COUNT,
                    G=min(h["draw"],h["direct"])>=.75*COUNT,
                    S=s,M=m and x["M"]["draw"]-x["V"]["draw"]>=.20*COUNT,
                    **{k:f and good(k) and x[k]["draw"]-h["draw"]>=.10*COUNT for k in "RO"})
    early,late = one("0"),one("12")
    return {k:early[k] and late[k] for k in early}


def synthetic():
    p = (1,0,1)
    other = [(0,0,1),(1,1,1),(1,0,3),(0,2,2)]
    z = Counter()
    for q in [p,*other]:
        classify(z,p,draw(p),draw(q))
    classify(z,p,draw(p),draw(p)[:-1])
    assert (z["legal"],z["size"],z["way"],z["shape"],z["multiple"],z["invalid"])==(4,1,1,1,1,1)
    goal = dict(n=128,word=128,draw=128,split=0,direct=128,three=128)
    edited = {k:dict(word=104,draw=104) for k in EDITS}
    edited["A"]["draw"]=78
    edited["V"]["draw"]=78
    standard = {k:(dict(goal) if k.startswith("P") else dict(goal,draw=91,split=37),edited)
                for k in CONDITIONS}
    assert grade(standard)==dict(F=True,W=True,G=False,S=True,M=True,R=True,O=True)
    standard["P12"][0]["draw"]=121
    assert grade(standard)==dict(F=False,W=True,G=False,S=False,M=False,R=False,O=False)
    print("DPA arithmetic counters and score boundaries checked")


def forecast(tag,arm):
    if tag=="DW1":
        return "FW"
    if tag.startswith("PW") and arm=="C":
        return "W"
    return ""


def join(r,fields):
    return " ".join(str(r[k]) for k in fields.split())


def report(later=False,export=False):
    tags = ("PW1R",) if later else ORIGINAL
    c = Codec()
    qs = material(c)
    summary = ["DPA | Whole answers /128 each. P practised, H held. Delays in other turns.",
               "Raw word, drawing from memory, named drawing, word right but recall wrong,",
               "all BCD recalls right, that with wrong target, first step, length, legal and invalid errors,",
               "then correct drawings after each edit. See details for word scores, rescues and spoils.",
               "Run Model Set Words Recall Named Split Three Gap First Length Legal Invalid S M V A R O"]
    fields = "word draw direct split three gap start length legal invalid"
    extra = "size shape way multiple named_rescue named_spoil"
    part = "word draw same_word same_draw word_rescue word_spoil rescue spoil start length legal invalid size shape way multiple"
    detail = ["DPA | All counts /128 unless marked as a single shape /16.",
              "Actual "+fields+" "+extra,
              "Other  "+part,
              "S full-state sum, M links, V cells, A mean, R reply drive, O final scores.",
              "Peaks before and after the state analogy, maximum replay difference.",
              "Order of shapes 0 to 7 is "+", ".join(n for n,t in w.SHAPES)+"."]
    by_shape = ["DPA | Same columns as details, /16 per row, stratified by shape.",
                "Actual "+fields+" "+extra,"Other  "+part]
    audits = {}
    raw = {}
    for tag in tags:
        checks = {}
        for name in ORDER[tag]:
            file = f"DPA_{tag}_{name}_result.json"
            data = load_json((WORK if export else TARGET)/file)
            source = load_json(HERE/"results"/tag/f"{tag}_{name}_result.json")["model"]
            assert data["meta"]==source and source["name"]==name and source["tag"]==tag
            assert list(sorted(data["panels"]))==sorted(qs)
            raw[file] = data
            sets = {}
            for k,item in qs.items():
                v = data["panels"][k]
                z,by = validate(v,item,c,not (tag.startswith("PW") and name[0] in "FG"))
                sets[k] = z
                a,b = z
                prefix = f"{name} {tag} {k} "
                summary.append(prefix+join(a,fields)+" "+" ".join(str(b[q]["draw"]) for q in EDITS))
                detail.append(prefix+"peaks "+join(v,"before after difference"))
                for i,(first,arms) in enumerate((z,*by)):
                    dest = detail if not i else by_shape
                    label = prefix+(str(i-1)+" " if i else "")
                    dest.append(label+"actual "+join(first,fields+" "+extra))
                    for op,r in arms.items():
                        dest.append(label+op+" "+join(r,part))
            checks[name] = grade(sets)
        for arm in dict.fromkeys(n[0] for n in ORDER[tag]):
            yes = []
            miss = []
            for m in "FWGSMRO":
                seq = "".join("P" if checks[arm+s][m] else "F" for s in "123")
                audits.setdefault(tag,[]).append(f"{arm} {m} {seq}")
                if seq=="PPP":
                    yes.append(m)
                if (m in forecast(tag,arm))!=(seq=="PPP"):
                    miss.append(m)
            summary.append(f"{tag} {arm} pass "+("".join(yes) or "none")+" wrong "+("".join(miss) or "none"))
    detail.extend(t+" "+x for t,v in audits.items() for x in v)
    files = {"second" if later else "digest":summary,
             "edits2" if later else "edits":detail,
             "shapes2" if later else "shapes":by_shape}
    if export:
        TARGET.mkdir(exist_ok=True)
        for file,data in raw.items():
            save_json(TARGET/file,data,compact=True)
    for key,lines in files.items():
        text = "\n".join(lines)+"\n"
        path = TARGET/(key+".txt")
        if export:
            path.write_text(text,encoding="utf-8",newline="\n")
        assert path.read_text(encoding="utf-8")==text
    print("\n".join(row for row in summary if " pass " in row))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--export",action="store_true")
    p.add_argument("--later",action="store_true")
    opt = p.parse_args()
    if opt.check:
        synthetic()
    else:
        report(opt.later,opt.export)
        if not opt.export and not opt.later and (TARGET/"second.txt").exists():
            report(True)
