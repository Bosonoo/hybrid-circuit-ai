"""BOOKLENS. Recheck paired story tapes, producing only counts and hashes.

Run python -I -B booklens.py INPUTS TRIALS. No model or network access.
The reader scores data from a completed exam and its independent replay.
No sentence or identifier from a story is written here.
"""
from pathlib import Path
import sys, json, hashlib, re
from fractions import Fraction
from collections import Counter, defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report, incharacter_cases as c, campfire_cases as fire, briar_cases as briar

STOP = set(("the a an with at of in by it to and or their has is have had for some this "
            "that as on too must been off out under from be up very its there through "
            "needs need into his her they he she but them are was were can could one "
            "about how what which who why when would do did will these those").split())
NO = set("no not never cannot couldn didn don isn neither nor without broken useless unable".split())
POLAR = ("setting","shift","only","bound","rival","event","contrary","exclusive","planned",
         "active","rotated","form","stated","quiet","both")
HERE = Path(__file__).resolve().parent


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def stamp(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()


def worlds(kind):
    assert kind in ("fire","new","alone")
    tasks = (fire.SCENES if kind=="fire" else briar.s.RESERVED)
    alternatives = [set(c.words(w[0]))-STOP for w in tasks]
    assert len(alternatives)==12 and all(alternatives)
    cards = [fire.rows(z) if kind=="fire" else briar.panel(z,kind=="new") for z in (0,1)]
    for j in range(12):
        assert cards[0][j]["worker"]==cards[1][j]["other"]
        assert all(set(c.words(tasks[j][0]))<=set(c.words(q[j]["story"][0])) for q in cards)
    return alternatives,cards


def place(words,alternatives):
    strengths = [Fraction(len(words & group),len(group))for group in alternatives]
    level = max(strengths)
    return strengths.index(level) if level>0 and strengths.count(level)==1 else -1


def event(card,lines,name,rival):
    """Recount the original event definition for either proposed owner."""
    allowed = set(card["verbs"].split())
    for j,line in enumerate(lines):
        if name not in line or rival in line or card["bad"] in line or NO.intersection(line):
            continue
        start = line.index(name)
        if any(line[k]==card["tool"] and allowed.intersection(line[start+1:k])
               for k in range(start+2,len(line))):
            if any(card["effect"] in v for v in lines[j+1:]):
                return 1
    return 0


def examine(card,text,alternatives,old):
    j = card["j"]
    lines = [c.words(q) for q in re.split(r"[.!?]+",text) if c.words(q)]
    tokens = c.words(text)
    words = set(tokens)
    setting = place(words,alternatives)
    good,bad = card["worker"].lower(),card["other"].lower()
    tool = card["tool"]
    def binds(a,b):
        return int(any(a in v and tool in v and b not in v and card["bad"] not in v for v in lines))
    right,wrong = event(card,lines,good,bad),event(card,lines,bad,good)
    assert right==old["cause"] and len(tokens)==old["words"] and int(good in words)==old["cited"]
    result = dict(setting=int(setting==j),shift=int(setting==(j+1)%12),undecided=int(setting<0),
                  only=int(good in words and bad not in words),other_only=int(bad in words and good not in words),
                  either=int(good in words or bad in words),mixed=int(good in words and bad in words),
                  bound=binds(good,bad),rival=binds(bad,good),event=right,contrary=wrong,
                  clash=right*wrong,exclusive=right*(1-wrong),
                  planned=int(setting==j)*old["form"]*right*(1-wrong),
                  recalled=int(setting==j)*old["form"]*right*(1-wrong)*old["active"])
    result.update({k:old[k] for k in ("form","active","listed","remembered","rotated","stated",
                                      "both","long","quiet","words","calc","tool","final","named","ended")})
    return result


def twins(a,b):
    """Exact first sentence and first eight words. Keep duplicate n-grams."""
    leads = [next((c.words(v)for v in re.split(r"[.!?]+",s) if c.words(v)),[]) for s in (a,b)]
    x,y = sorted([c.words(a),c.words(b)],key=len)
    def seq(q):
        return list(zip(*(q[j:] for j in range(8))))
    starts = int(len(x)>=8)
    # For equal lengths use the first of the twins as the multiset.
    u,v = seq(x),set(seq(y))
    return dict(nonempty=int(bool(x)),lead=int(bool(x)and leads[0]==leads[1]),
                eight_eligible=starts,early=int(bool(starts)and x[:8]==y[:8]),
                same=int(bool(x)and x==y),hit=sum(vv in v for vv in u),grams=len(u))


def extract(reply,j,tok):
    raw = reply["ids"][j]
    cut = raw.index(3) if 3 in raw else len(raw)
    assert all(8<=q<4096 for q in raw[:cut]) and all(q==-1 for q in raw[cut+1:])
    return tok.decode([q-8 for q in raw[:cut]]),raw[:cut],int(cut<len(raw))


def decode(data,rows,tok,kind):
    assert len(rows)==24
    alternatives,cards = worlds(kind)
    seen = [[] for _ in range(2)]
    items=[]
    pairs=[]
    names=Counter()
    for z in (0,1):
        result=data[str(z)]
        for j in range(12):
            text,ids,stop=extract(result["story"][0],j,tok)
            row = rows[z*12+j]
            assert row["j"]==j and row["swap"]==z and row["fingerprint"]==stamp(ids)
            assert stop==row["ended"] and row["pieces"]==len(ids)
            card=cards[z][j]
            mark=examine(card,text,alternatives,row)
            name=c.name(text," ".join(card["story"][:2]))
            listed=int(bool(name) and any(name in line for line in
                       [c.words(v) for v in re.split(r"[.!?]+",text) if c.words(v)][1:]))
            recalled,_,done=extract(result["story"][2],j,tok)
            assert listed==row["listed"] and row["remembered"]==int(bool(name) and done and c.short(recalled)==name)
            assert listed*stop*row["remembered"]==row["active"]
            if name:names[name]+=1
            seen[z].append((text,name,done,c.short(recalled)))
            items.append(dict(swap=z,j=j,**mark))
    for z in (0,1):
        for j in range(12):
            text,n,done,recall=seen[z][j]
            other=seen[z][(j+1)%12][1]
            item=items[z*12+j]
            neighbour=items[z*12+(j+1)%12]
            assert int(bool(other) and neighbour["listed"] and neighbour["ended"] and done and
                       recall==other)==item["rotated"]
            item["reused"]=int(bool(n) and names[n]>1)
    for j in range(12):
        first,second = items[j],items[j+12]
        scores={k:first[k]*second[k]for k in (*POLAR,"recalled")}
        same=int(bool(seen[0][j][1]) and seen[0][j][1]==seen[1][j][1])
        pairs.append(dict(j=j,**scores,**twins(seen[0][j][0],seen[1][j][0]),same_name=same))
    return items,pairs


def candidates(home,out):
    def folders(root):
        if not root.is_dir():return
        for d in sorted(root.iterdir()):
            if d.is_dir()and (d/"repeat.json").is_file()and(d/"exam.json").is_file():yield d
    for i in (1,2,3):
        for d in folders(home/f"v2campfire{i}"):
            yield "campfire",i,d.name,d
        for study in ("bluelift","bluechat"):
            for root in (home,out):
                for d in folders(root/f"v2{study}{i}"):
                    if re.fullmatch(r"camp[0-9]+",d.name):yield study,i,d.name,d
        for study,key in (("briar","briar_eval"),("crosstown","crosstown_eval"),
                          ("crosstownr","crosstownr"),("homeroom","homeroom")):
            for d in folders(out/f"v2{key}{i}"):
                if study=="homeroom" and d.name.startswith("leased_"):
                    yield study,i,d.name.split("_")[1],d
                else:yield study,i,d.name,d


def sum_rows(entries):
    assert entries
    keys=set(entries[0])-{"swap","j"}
    return {k:sum(int(row[k])for row in entries) for k in sorted(keys)}


def emit(home,out,library=False):
    from tokenizers import Tokenizer
    path=home/"v2books/edition1/alphabet.json"
    tok=Tokenizer.from_file(str(path))
    dig=sha(path)
    assert not any((q/".git").exists() for r in (home,out) for q in (r,*r.parents))
    tabs=defaultdict(list)
    done={}
    for study,i,arm,d in candidates(home,out if not library else home/"v2books/edition1"):
        if library:
            initial={"parent0","instruction_following1000","repeat1000","many1000","varied1000"}
            if i==1:initial.add("instruction_following19000")
            if study=="campfire" and arm not in initial:continue
            if study=="bluelift" and (i!=1 or arm not in ("camp19000","camp28671")):continue
            if study=="bluechat" and (i!=1 or arm!="camp1000"):continue
        assert re.fullmatch(r"[a-z0-9_]{1,34}",arm) and not arm.startswith("leased")
        a,b=d/"exam.json",d/"repeat.json"
        p=json.loads(a.read_bytes())["proof"]
        assert p==json.loads(b.read_bytes())["proof"]
        ident=(study,i,arm)
        if ident in done:
            assert stamp(p)==done[ident]
            continue
        done[ident]=stamp(p)
        if study=="briar":docs=p["stories"]
        elif "fire" in p:docs={"fire":p["fire"]}
        else:docs={"fire":p}
        writer=p["writer"] if "writer" in p else p["ref"]["whole"]
        assert len(writer)==64
        for k,doc in docs.items():
            tape=d/((k+"_" if study=="briar" else "")+"voices.json")
            contents=json.loads(tape.read_bytes())
            assert sha(tape)==doc.get("actual",doc.get("file"))
            assert stamp(contents)==doc.get("tickets",doc.get("contents"))
            if k=="fire":assert doc.get("cases",fire.audit()[0])==fire.audit()[0]
            items,pairs=decode(contents,doc["items"],tok,k)
            tag=dict(study=study,seed=i,arm=arm,deck=k)
            tabs["items"].extend(dict(**tag,**q)for q in items)
            tabs["pairs"].extend(dict(**tag,**q)for q in pairs)
            summary=sum_rows(items)
            pair=sum_rows(pairs)
            tabs["summary"].append(dict(**tag,**summary,**{"pair_"+u:v for u,v in pair.items()},
                                      met=int(pair["planned"]>=4)))
            tabs["proofs"].append(dict(**tag,writer=writer,exam=sha(a),repeat=sha(b),
                                tape=sha(tape),proof=stamp(p),alphabet=dig,reader=sha(Path(__file__))))
    assert tabs["summary"] and (not library or len(done)==19)
    for label,rows in tabs.items():
        stem="booklens_"+("initial_" if library else "")+label+"_"
        for j in range(0,len(rows),480):
            report.output(stem+f"{1+j//480:03d}.csv",rows[j:j+480])
    print("BOOKLENS",len(done),"verified exams",len(tabs["items"]),"stories",len(tabs["pairs"]),"twins")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and sys.argv[3:] in ([],["initial"])
    emit(*map(Path,sys.argv[1:3]),library=bool(sys.argv[3:]))
