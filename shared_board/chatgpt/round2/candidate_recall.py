"""B1f. Score actual words. Keep the entire factorial comparison paired."""
from pathlib import Path
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from candidate_factsets import GROUPS,ROOT,WRITE,ASK,N,SEEDS
from lessons import WORK,HERE,load_json,save_json
from candidate_model import NAMES
from assess import has,refusal
from refer_report import long
from silent_night import fingerprint

FOLDER = HERE/"results/B1f"
EDGES = [(a,b) for a in GROUPS for b in GROUPS if
         sum(x!=y for x,y in zip(a,b))==1 and a<b]


def panel(key,rows):
    assert len(rows)==N
    totals = Counter()
    masks = []
    words = key["answers"]
    for topic,row in zip(key["labels"],rows,strict=True):
        assert len(row)==8
        all8,verbatim,complete = True,True,True
        for (s,v,old),(said,end) in zip(topic,row,strict=True):
            assert isinstance(said,str) and isinstance(end,bool)
            target = key["refusal"] if v is None else words[s].format(v=v)
            exact = said==target
            if v is None:
                assert old is None
                ok = refusal(said)
                totals["unknown"] += ok
                stem = words[s].split("{v}")[0].strip().lower()
                totals["invented"] += (not ok and stem in said.lower())
            else:
                ok = has(said,v)
                totals["known"] += ok
                totals["declined"] += refusal(said)
                if v!=old:
                    totals["newest"] += ok
                    stale = has(said,old)
                    totals["stale"] += stale
                    ok = ok and not stale
                else:
                    totals["kept"] += ok
            totals["exact"] += exact
            totals["ended"] += end
            totals["spoken"] += exact and end
            all8 &= ok
            verbatim &= exact
            complete &= exact and end
        totals["exact8"] += verbatim
        totals["spoken8"] += complete
        masks.append(all8)
    metrics = dict(n=N,all8=sum(masks),exact8=totals["exact8"],spoken8=totals["spoken8"])
    for tag,num in dict(known=6,newest=2,stale=2,kept=4,unknown=2,invented=2,declined=6,
                        exact=8,ended=8,spoken=8).items():
        metrics[tag] = totals[tag]*100/(N*num)
    return metrics,masks,totals


def check(key,seed,used):
    assert key["seed"]==seed and key["salts"]==list(SEEDS)
    assert len(key["labels"])==N and len(key["answers"])==8
    assert len(set(key["inputs"].values()))==len(GROUPS) and set(key["inputs"])==set(GROUPS)
    assert all(("{v}" in s) for s in key["answers"])
    assert key["check"]["forms"]==96 and len(key["check"]["templates"])==32
    for rows,sum_ in zip(key["usage"],(6*N,2*N,8*N),strict=True):
        assert len(rows)==8 and sum(map(sum,rows))==sum_
        assert all(len(t)==4 and min(t)>0 and max(t)-min(t)<=1 for t in rows)
    n = len(used)
    for row in key["labels"]:
        assert sorted(s for s,v,o in row)==list(range(8))
        assert sum(v is None and o is None for s,v,o in row)==2
        assert sum(v!=o for s,v,o in row)==2
        for s,v,old in row:
            for w in {v,old}-{None}:
                assert w.isalpha() and len(w)==8 and w.lower() not in used
                used.add(w.lower())
    assert len(used)-n==8*N


def report(export=False):
    results,sets = {},{}
    lines = ["B1f | Which message changes the chance of getting all eight right?",
             "Bits in order for fresh statement, correction and question. 0 known forms, 1 new.",
             "All values new on every row. Each bit changes only those prompts within a matched set.",
             "Whole history counts /128, first L1 B, then verbatim, then verbatim and terminated.",
             "Known /768, newest and stale /256, kept /512, unknown /256.",
             "False refusals /768, invented (L1 stem rule) /256, exact and ended /1024, unfinished /1024.",
             "Run set    8/8 exact done    known new old kept unk   refuse invent   full unfin"]
    edges = ["Paired histories changing exactly one type of message.",
             "Each cell shows histories lost, gained and net change out of 128. No independence assumed."]
    seen,first = set(),None
    for seed in range(1,4):
        file = FOLDER/f"{seed}_key.json"
        if export:
            save_json(file,load_json(ROOT/file.name),compact=True)
        key = load_json(file)
        check(key,seed,seen)
        if not first:
            first = key["check"]
        assert key["check"]==first
        sets[seed] = key
    from candidate_seal import check as check_seal
    check_seal("forms")
    if (HERE/"candidate_blind.py").is_file():
        from candidate_blind import BOOK
        assert fingerprint(BOOK)==first["templates"]
    else:
        raise FileNotFoundError("The final test templates have not been sealed.")
    for name in NAMES:
        path = FOLDER/f"B1f_{name}_result.json"
        if export:
            save_json(path,load_json(WORK/path.name),compact=True)
        data = load_json(path)
        key = sets[int(name[1])]
        manifest = load_json(HERE/"results/B1p"/f"B1_{name}_package_result.json")
        src = manifest["source"]
        meta = load_json(HERE/"results"/src/f"{src}_{name}_language_result.json")["meta"]
        assert manifest["model_hash"]==meta["model_hash"]
        assert data["meta"]==meta and data["name"]==name and data["source"]==src
        assert manifest["ended"]<=data["started"]<=data["ended"]
        if name[0]=="C":
            before = data
        else:
            assert before["meta"]["practice"]==meta["practice"]
            assert all(abs(before["meta"][k]/meta[k]-1)<.01 for k in ("trainable","total"))
        all8,results[name] = {},{}
        for k in GROUPS:
            rec = data[k]
            assert rec["inputs"]==key["inputs"][k] and rec["inputs"]==before[k]["inputs"]
            example = rec["first"]
            assert len(example)==30 and [r[1:] for r in example[22:]]==rec["outputs"][0]
            for j,(q,_,_) in enumerate(example):
                bit = 0 if j<6 else 1 if j in WRITE[6:] else 2 if j in ASK else None
                old = data["000"]["first"][j][0]
                new = data["111"]["first"][j][0]
                assert (old==new)==(bit is None)
                assert q==(old if bit is None or k[bit]=="0" else new)
            r,m,raw = panel(key,rec["outputs"])
            all8[k] = m
            results[name][k] = r
            values = [r[x] for x in ("all8","exact8","spoken8")]
            values += [raw[x] for x in ("known","newest","stale","kept","unknown","declined","invented","spoken")]
            values.append(8*N-raw["ended"])
            lines.append(f"{name}  {k} "+" ".join(f"{t:4}" for t in values))
        edges.append(name+"  old new     lost gain change")
        for a,b in EDGES:
            lost = sum(i and not j for i,j in zip(all8[a],all8[b]))
            gain = sum(j and not i for i,j in zip(all8[a],all8[b]))
            assert gain-lost==sum(all8[b])-sum(all8[a])
            edges.append(f"    {a} {b}       {lost:3}  {gain:3}  {gain-lost:+4}")
        for side in ("first","last"):
            step = [(a,b) for a,b in EDGES if (a=="000" if side=="first" else b=="111")]
            drops = {a+"->"+b:sum(all8[a])-sum(all8[b]) for a,b in step}
            worst = max(drops.values())
            edges.append(f"    {side} largest loss {worst:+d}   "+", ".join(x for x in drops if drops[x]==worst))
    lines.extend(edges)
    for arm in "CG":
        for k in GROUPS:
            tests = [long(results[arm+j][k]) for j in "123"]
            passed = all(tests)
            lines.append(arm+" "+k+" "+"".join("P" if ok else "F" for ok in tests)+
                         (" PASS" if passed else " FAIL")+(" RIGHT" if passed==(k=="000") else " WRONG"))
    path = FOLDER/"digest.txt"
    out = "\n".join(lines)+"\n"
    if export:
        path.write_text(out,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==out
    print(out)
    return results


if __name__=="__main__":
    report("--export" in sys.argv)
