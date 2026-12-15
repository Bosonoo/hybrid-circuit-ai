"""DPX. Compare word and pen continuations from an identical internal state."""
from pathlib import Path
from collections import Counter
from itertools import product
import random
import argparse
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from world_exam import checked,run,setup,answer,clock
from world_units import Codec,NAMES,world as w,source_id
from world_text import pack
from world_report import validate_answers

N = 16
WANT = {p:w.strokes(p)+"\n" for p in w.PICTURES}
LEGAL = set(WANT.values())
BRANCH = ("words","recall","named","conflict")
assert len(LEGAL)==64


def panel(delay):
    assert delay in (0,12)
    rows = []
    rng = random.Random(3771012)
    for p,forms in product(w.PICTURES, product((0,1),repeat=4)):
        s,k,d = p
        flip = (s,k,(d+2)%4)
        old = rng.choice([x for x in w.PRACTISED if x not in (p,flip)])
        i,j,a,b = forms
        text = w.words(p)
        intro = ("My picture is ","I want ")[i]+w.words(old)+"."
        change = ("No, my picture is ","Actually, I want ")[j]
        bridge = [t[0] for t in w.tw.Session(rng,12).run()]
        assert all("picture" not in t for t in bridge)
        def past(x):
            return [intro,change+w.words(x)+"."]+bridge[:delay]
        ask = ("What is my picture?","Which picture do I want?")[a]
        now = ("Draw ","Please draw ")[b]+text+"."
        rows.append((p,past(p),past(flip),(ask,"Draw my picture.",now)))
    assert len(rows)==64*N
    return rows


@torch.inference_mode()
def observe(net,c,rows,device):
    params = net.physical()
    def block(q,state=None):
        ids = torch.tensor([[c.question(s) for s in lines] for lines in q],device=device)
        return run(net,ids,params,state)
    def decode(z):
        return [answer(c,v) for v in z.cpu().tolist()]
    def ask(q,s):
        code,_ = block([[t] for t in q],s)
        return decode(code[:,0])
    result = []
    for start in range(0,len(rows),64):
        batch = rows[start:start+64]
        _,left,right,q = zip(*batch)
        first,s = block(left)
        _,other = block(right)
        before = [t.clone() for t in s]
        what,memory,named = zip(*q)
        names = ask(what,s)
        recall = ask(memory,s)
        direct = ask(named,s)
        contrast = ask(named,other)
        assert all(torch.equal(x,y) for x,y in zip(before,s))
        result.extend(zip(decode(first[:,1]),names,recall,direct,contrast))
    return dict(inputs=source_id(repr(rows).encode()),answers=pack([x for r in result for x in r]))


def probe(names,tag,device):
    c = Codec()
    if tag=="DW1R":
        from world_revision import make,STEPS
    else:
        from world_fit import make,UPDATES as STEPS
    bank = {str(t):panel(t) for t in (0,12)}
    for n in names:
        net,_,m = checked(n,c,device,tag,make,STEPS)
        panels = {t:observe(net,c,v,device) for t,v in bank.items()}
        save_json(WORK/f"DPX_{tag}_{n}_result.json",dict(model=m,panels=panels),compact=True)
        print(clock(),tag,n,"questions answered",flush=True)


def equal_prefix(x,y):
    return next((i for i,(a,b) in enumerate(zip(x,y)) if a!=b),min(len(x),len(y)))


def measures(batch):
    a = Counter()
    wrong = Counter()
    for p,(ack,name,r,u,v) in batch:
        target = WANT[p]
        literal = "your picture is "+w.words(p)+".\n"
        said = name==literal.capitalize()
        hit = r==target
        length = r.endswith("\n") and len(r)==len(target) and set(r[:-1])<=set(w.STEPS)
        a.update(dict(n=1,ack=ack=="Okay, "+literal,words=said,recall=hit,named=u==target,
                      conflict=v==target,split=said and not hit,first=r[0:1]==target[0],length=length,
                      same=u==v,rescue=not hit and u==target,spoil=hit and u!=target))
        if not hit:
            wrong[r] += 1
            a.update(dict(e=1,start=r[0:1]==target[0],size=length,legal=r in LEGAL,
                          prefix=equal_prefix(r,target)))
    a["modal"] = wrong.most_common(1)[0][1] if wrong else 0
    return a,repr(wrong.most_common(1)[0][0]) if wrong else "-"


def grade(old,new):
    full = lambda z,key,v:100*z[key]>=v*z["n"]
    return dict(F=all(full(old,j,95) for j in BRANCH),W=full(new,"words",90),
                D=all(full(new,j,75) for j in BRANCH[1:]),
                E=full(new,"words",90) and full(new,"split",10),
                L=full(new,"first",90) and full(new,"length",90),
                S=full(new,"same",95))


def report(tag,export=False):
    folder = HERE/"results"/"DPX"
    c = Codec()
    keys = "n ack words recall named conflict split first length same rescue spoil e start size legal prefix modal"
    lines = [f"DPX | {tag} | Same state before asking. Counts, including end marker.",
             "Split = described correctly but missed from memory. First and length on all recalls.",
             "Same compares named requests with conflicting versus compatible histories.",
             "Rescue, spoil compare named to recall on identical state.",
             "e = wrong recalls. Last five counts on errors only. Prefix is sum of exact prefix lengths.",
             "Modal is frequency of the most common wrong recall followed by that reply.",
             "Name gap split "+keys+" reply"]
    detail = ["Name gap size shape first "+keys+" reply"]
    bank = {str(t):panel(t) for t in (0,12)}
    marks = {}
    for n in NAMES:
        path = folder/f"DPX_{tag}_{n}_result.json"
        if export:
            save_json(path,load_json(WORK/path.name),compact=True)
        z = load_json(path)
        m = load_json(HERE/"results"/tag/f"{tag}_{n}_result.json")["model"]
        assert z["model"]==m and set(z["panels"])==set(bank)
        for gap,rows in bank.items():
            x = z["panels"][gap]
            assert source_id(repr(rows).encode())==x["inputs"]
            flat = validate_answers(x["answers"],c,5*len(rows))
            records = [(row[0],flat[i*5:i*5+5]) for i,row in enumerate(rows)]
            def count(data,label,where):
                a,word = measures(data)
                assert a["e"]+a["recall"]==a["n"]
                where.append(f"{n} {gap} {label} "+" ".join(str(a[k]) for k in keys.split())+" "+word)
                return a
            old = count([r for r in records if r[0] not in w.HELD],"seen",lines)
            new = count([r for r in records if r[0] in w.HELD],"new",lines)
            assert (old["n"],new["n"])==(56*N,8*N)
            marks[n,gap] = grade(old,new)
            for p in w.PICTURES:
                v = count([r for r in records if r[0]==p],w.words(p),detail)
                assert v["n"]==N
    lines.append("")
    for n in NAMES:
        for gap in bank:
            lines.append(f"{n} {gap} "+" ".join(k+("+" if v else "-") for k,v in marks[n,gap].items()))
    for arm in "CG":
        passed = [k for k in marks[arm+"1","0"] if all(row[k] for (n,g),row in marks.items() if n[0]==arm)]
        lines.append(arm+" pass "+(" ".join(passed) or "none"))
    for suffix,parts in (("digest",lines),("detail",detail)):
        path = folder/(tag+"_"+suffix+".txt")
        content = "\n".join(parts)+"\n"
        if export:
            path.write_text(content,encoding="utf-8",newline="\n")
        assert path.read_text(encoding="utf-8")==content
    print("\n".join(lines))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="*")
    p.add_argument("--tag",default="DW1",choices=("DW1","DW1R"))
    p.add_argument("--device",default="cuda")
    p.add_argument("--export",action="store_true")
    a = p.parse_args()
    if a.names:
        setup()
        assert not a.export
        probe(a.names,a.tag,a.device)
    elif a.export:
        report(a.tag,True)
    else:
        report("DW1")
        if (HERE/"results"/"DPX"/"DW1R_digest.txt").is_file():
            report("DW1R")
