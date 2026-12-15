"""DPT. First wrong choice along each unchanged public DPA path."""
import argparse
from collections import Counter
from itertools import chain
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from picture_compare_report import (HERE, LEGAL, Codec, COUNT, ORIGINAL, ORDER, draw,
                                    load_json, material, validate_answers, w, words)

ROOT = HERE/"results"/"DPA"
DEST = HERE/"results"/"DPT"
REQUIRED = ("start","straight","turn","end")
CHOICES = ("forward","left","back","right","stop","missing","other","step")
COLUMNS = ("n exact leg wrong start straight turn end boundary wordbound legal "
           "invalid invbound both same").split()
GRADES = "FTBN"


def decision(prev,answer):
    if answer=="":
        return "missing"
    if answer=="\n":
        return "stop"
    if answer not in w.STEPS:
        return "other"
    if not prev:
        return "step"
    return CHOICES[(w.STEPS.index(answer)-w.STEPS.index(prev))%4]


def examine(counts,shape,output,verbal):
    goal = draw(shape)
    counts["n"] += 1
    counts["leg"] += output.startswith(goal[:w.SIZES[shape[0]][1]])
    for i,expected in enumerate(goal):
        prev = goal[i-1] if i else ""
        need = ("start" if not i else "end" if expected=="\n" else
                "straight" if expected==prev else "turn")
        counts["at_"+need] += 1
        actual = output[i:i+1]
        if actual==expected:
            continue
        boundary = need in ("turn","end")
        illegal = output not in LEGAL
        counts["wrong"] += 1
        counts[need] += 1
        counts["boundary"] += boundary
        counts["wordbound"] += boundary and verbal
        counts["legal"] += not illegal
        counts["invalid"] += illegal
        counts["invbound"] += boundary and illegal
        option = decision(prev,actual)
        counts[need,option] += 1
        if illegal:
            counts["bad",need,option] += 1
        return i,actual,need
    # DPA disallows content after a newline.
    assert output==goal
    counts["exact"] += 1
    return None


def verify(v):
    assert sum(v[k] for k in REQUIRED)==v["wrong"]==v["legal"]+v["invalid"]
    assert v["wrong"]+v["exact"]==v["n"]==v["at_start"]
    assert v["same"]<=v["both"]<=v["wrong"]
    assert v["wordbound"]<=v["boundary"]==v["turn"]+v["end"]
    assert v["invbound"]<=min(v["boundary"],v["invalid"])
    assert v["at_end"]==v["exact"]+v["end"]
    assert sum(v["bad",a,b] for a in REQUIRED for b in CHOICES)==v["invalid"]
    for key in REQUIRED:
        assert sum(v[key,b] for b in CHOICES)==v[key]<=v["at_"+key]


def read(panel,data,codec):
    assert panel["inputs"]==data["inputs"]
    replay = validate_answers(data["answers"]["actual"],codec,3*COUNT)
    stats = [[Counter(),Counter()] for _ in range(8)]
    for i,row in enumerate(panel["rows"]):
        p = row[0][0]
        assert p[1]==i//16
        verbal = words(p)==replay[3*i]
        a,b = stats[p[1]]
        first = examine(a,p,replay[3*i+1],verbal)
        second = examine(b,p,replay[3*i+2],verbal)
        category = lambda s: s[2] if s else "exact"
        a["pair",category(first),category(second)] += 1
        if first is not None and second is not None:
            for v in (a,b):
                v["both"] += 1
                v["same"] += first==second
    sums = tuple(sum(items,Counter()) for items in zip(*stats))
    for v in chain(sums,*stats):
        verify(v)
    assert all(v["n"]==COUNT for v in sums)
    assert all(v["n"]==16 for v in chain(*stats))
    return sums,stats


def grade(held,seen):
    n,m = held["wrong"],held["boundary"]
    t = n>=16 and m*4>=3*n
    return dict(F=20*held["leg"]>=19*COUNT and 20*seen["exact"]>=19*COUNT,
                T=t,B=t and 10*held["wordbound"]>=7*n,
                N=held["both"]>=16 and 2*held["same"]>=held["both"])


def check():
    p = (1,0,1)
    v = Counter()
    sample = (draw(p),"888888","8888882\n","888888444444\n","886\n","\n")
    for output in sample:
        examine(v,p,output,True)
    verify(v)
    assert (v["exact"],v["leg"],v["wrong"],v["end"],v["invalid"],v["invbound"])==(1,4,5,3,4,2)
    assert (v["end","missing"],v["end","back"],v["end","left"])==(1,1,1)
    assert (v["at_straight"],v["at_end"])==(22,4)
    for candidate in w.PICTURES:
        for alternative in w.PICTURES:
            table = Counter()
            examine(table,candidate,draw(alternative),False)
            verify(table)
            if candidate[0::2]==alternative[0::2] and candidate!=alternative:
                assert table["boundary"]==1
    e = dict(leg=122,exact=122,wrong=16,boundary=12,wordbound=12,both=16,same=8)
    assert all(grade(e,e).values())
    f = dict(e,leg=121,boundary=11,same=7)
    assert not any(grade(f,e).values())
    print("DPT legal alternatives, malformed responses and score boundaries checked")


def refs(later):
    lines = (ROOT/("second.txt" if later else "digest.txt")).read_text(encoding="utf-8").splitlines()
    ref = {}
    for line in lines[5:]:
        parts = line.split()
        if parts[2]=="pass":
            continue
        name,tag,cond = parts[:3]
        assert (name,tag,cond) not in ref
        ref[name,tag,cond] = [int(parts[i]) for i in [4,5,9,11,12]]
    return ref


def summarize(v):
    return " ".join(map(str,[v[k] for k in COLUMNS]+[v["at_"+k] for k in REQUIRED]))


def header():
    return ["DPT | Count at the first wrong character only. R recall, D named.",
            "H held, P practised. 0 and 12 are messages between correction and drawing.",
            "Leg = complete first leg. Boundary = turn or end. Wordbound also said the right words.",
            "Legal / invalid count errors. Invbound counts invalid errors at boundaries.",
            "Both = both questions failed, same = same first error position and wrong character.",
            "At counts include the failed position and only perfectly correct prefixes.",
            "Run Model Set Ask "+" ".join(COLUMNS+['at_'+k for k in REQUIRED])]


def expected(tag,arm):
    if tag=="DW1":
        return "FTB" if arm=="C" else "FT"
    if tag=="DW1R":
        return "F" if arm=="G" else ""
    return "T" if arm=="C" else ""


def report(later,export):
    codec = Codec()
    book = material(codec)
    reference = refs(later)
    summary = header()
    shapes = header()+["An extra column after Ask gives shape index 0 to 7 per DPA."]
    pooled = header()+["All seeds together in each delay, and both delays together per split."]
    errors = ["DPT | First mistakes only. All includes invalid. Bad only malformed.",
              "Run Model Set Ask Subset Required "+" ".join(CHOICES)]
    labels = (*REQUIRED,"exact")
    pairs = ["DPT | All seeds. The rows are recall, columns the corresponding named request.",
             "No proof of shared mechanism. Both requests begin at the same state.",
             "Arm Model Set Recall "+" ".join(labels)]
    for tag in (("PW1R",) if later else ORIGINAL):
        answers = {}
        totals = {}
        for name in ORDER[tag]:
            file = ROOT/f"DPA_{tag}_{name}_result.json"
            data = load_json(file)
            assert (data["meta"]["name"],data["meta"]["tag"])==(name,tag)
            assert set(data["panels"])==set(book)
            recall = {}
            for label,panel in book.items():
                results,by = read(panel,data["panels"][label],codec)
                a,b = results
                assert reference.pop((name,tag,label))==[
                    a["exact"],b["exact"],COUNT-a["start"],a["legal"],a["invalid"]]
                recall[label] = a
                for j,question in enumerate("RD"):
                    v = results[j]
                    lead = f"{name} {tag} {label} {question} "
                    summary.append(lead+summarize(v))
                    for i,rows in enumerate(by):
                        shapes.append(lead+str(i)+" "+summarize(rows[j]))
                    for k in (label,label[0]):
                        totals.setdefault((name[0],k,question),Counter()).update(v)
                    for prefix,subgroup in (((),"All"),(("bad",),"Bad")):
                        for req in REQUIRED:
                            nums = [v[prefix+(req,x)] for x in CHOICES]
                            errors.append(lead+subgroup+" "+req+" "+" ".join(map(str,nums)))
            checks = [grade(recall["H"+d],recall["P"+d]) for d in ("0","12")]
            answers[name] = {k:all(t[k] for t in checks) for k in GRADES}
        for arm in dict.fromkeys(n[0] for n in ORDER[tag]):
            seq = {k:"".join("P" if answers[arm+s][k] else "F" for s in "123") for k in GRADES}
            passed = "".join(k for k in GRADES if seq[k]=="PPP")
            wrong = "".join(k for k in GRADES if (k in passed)!=(k in expected(tag,arm)))
            summary.append(f"{tag} {arm} pass {passed or 'none'} wrong {wrong or 'none'} "+
                           " ".join(k+"="+v for k,v in seq.items()))
        for (arm,label,ask),v in totals.items():
            verify(v)
            assert v["n"]==COUNT*(6 if len(label)==1 else 3)
            pooled.append(f"{arm} {tag} {label} {ask} "+summarize(v))
            for prefix,subgroup in (((),"All"),(("bad",),"Bad")):
                for req in REQUIRED:
                    nums = [v[prefix+(req,x)] for x in CHOICES]
                    errors.append(f"{arm} {tag} {label} {ask} {subgroup} {req} "+" ".join(map(str,nums)))
            if ask=="R":
                partner = totals[arm,label,"D"]
                for x in labels:
                    nums = [v["pair",x,y] for y in labels]
                    assert sum(nums)==v[x]
                    assert sum(v["pair",y,x] for y in labels)==partner[x]
                    pairs.append(f"{arm} {tag} {label} {x} "+" ".join(map(str,nums)))
                assert v["pair","exact","exact"]==v["n"]-v["wrong"]-partner["wrong"]+v["both"]
    assert not reference
    if export:
        DEST.mkdir(exist_ok=True)
    for name,rows in zip(("digest","shapes","totals","errors","pairs"),(summary,shapes,pooled,errors,pairs)):
        base = ("second" if name=="digest" else name+"2") if later else name
        path = DEST/(base+".txt")
        text = "\n".join(rows)+"\n"
        if export:
            path.write_text(text,encoding="utf-8",newline="\n")
        assert path.read_text(encoding="utf-8")==text
    print("\n".join(line for line in summary if " pass " in line))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export",action="store_true")
    parser.add_argument("--later",action="store_true")
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    else:
        report(args.later,args.export)
        if not args.export and not args.later and (DEST/"second.txt").is_file():
            report(True,False)
