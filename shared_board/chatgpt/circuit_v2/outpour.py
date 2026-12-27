"""Count whole words, repetitions, mirrored overlap and real stops in the same tapes.
python -I -B outpour.py INPUTS TRIALS
Local reader only. No stories exported.
"""
from pathlib import Path
import json,sys,itertools,re
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import booklens as b
import report

KEYS=("words","grams","distinct_six","unique_lines","lines","long","ended")
GROUPS=("homeroom","breakwater","crosstown","crosstownr","briar","tinker","bluechat","campfire")


def flags(r):
    many=int(r["words"]>=300)
    assert many==r["long"] and r["grams"]==max(0,r["words"]-5)
    div=int(many and r["distinct_six"]*10<3*r["grams"])
    single=int(many and r["singles"]*2>=r["words"])
    dominant=int(many and r["common"]*2>=r["words"])
    return dict(flat=div,letters=single,dominant=dominant,flag=max(div,single,dominant),
                overrun=int(not r["ended"]),finished=many*r["ended"])


def measure(text,ended):
    words=b.c.words(text)
    grams=list(zip(*(words[j:]for j in range(6))))
    lines=[" ".join(b.c.words(v))for v in re.split(r"[.!?]+",text)if b.c.words(v)]
    count=Counter(words)
    n=len(words)
    out=dict(words=n,grams=len(grams),distinct_six=len(set(grams)),unique_lines=len(set(lines)),
             lines=len(lines),long=int(n>=300),ended=ended,types=len(count),
             singles=sum(len(v)==1 for v in words),common=max(count.values(),default=0),
             longest=max((len(list(v))for _,v in itertools.groupby(words)),default=0))
    return dict(**out,**flags(out))


def reduce(rows,pairs):
    assert len(rows)==24 and len(pairs)==12
    out={k:sum(r[k]for r in rows)for k in rows[0]}
    out["max_run"]=max(r["longest"]for r in rows)
    out.update({"pair_"+k:sum(r[k]for r in pairs)for k in pairs[0]})
    return out


def sources(home,out):
    for s,i,a,d in b.candidates(home,out):
        if s not in GROUPS:continue
        if s=="campfire"and a!="parent0":continue
        yield s,i,a,d
    for s,key in (("tinker","tinker_eval"),("breakwater","breakwater")):
        for i in (1,2,3):
            root=out/f"v2{key}{i}"
            if not root.is_dir():continue
            for d in sorted(root.iterdir()):
                if d.is_dir() and(d/"repeat.json").is_file():
                    a=d.name.split("_")[1]if d.name.startswith("leased_")else d.name
                    yield s,i,a,d


def emit(home,out):
    from tokenizers import Tokenizer
    alphabet=home/"v2books/edition1/alphabet.json"
    tok=Tokenizer.from_file(str(alphabet))
    charts=defaultdict(list)
    seen={}
    for s,i,a,d in sources(home,out):
        assert re.fullmatch("[a-z0-9_]{1,34}",a) and not a.startswith("leased")
        tag=dict(study=s,seed=i,arm=a)
        ex,replay=d/"exam.json",d/"repeat.json"
        result=json.loads(ex.read_bytes())["proof"]
        assert result==json.loads(replay.read_bytes())["proof"]
        if (s,i,a)in seen:
            assert seen[s,i,a]==b.stamp(result)
            continue
        seen[s,i,a]=b.stamp(result)
        folder="stories"in result
        doc=result["stories"]["fire"]if folder else result.get("fire",result)
        stream=d/("fire_voices.json"if folder else "voices.json")
        tape=json.loads(stream.read_bytes())
        assert b.sha(stream)==doc.get("actual",doc.get("file"))
        assert b.stamp(tape)==doc.get("tickets",doc.get("contents"))
        writer=result["writer"] if "writer"in result else result["ref"]["whole"]
        assert re.fullmatch("[0-9a-f]{64}",writer)
        assert len(doc["items"])==24
        raw=[]
        rows=[]
        for t,r in enumerate(doc["items"]):
            z,j=divmod(t,12)
            text,ids,end=b.extract(tape[str(z)]["story"][0],j,tok)
            assert r["j"]==j and r["swap"]==z and b.stamp(ids)==r["fingerprint"]
            q=measure(text,end)
            assert all(r[k]==q[k]for k in KEYS)
            charts["items"].append(dict(**tag,swap=z,j=j,**q))
            rows.append(q)
            raw.append(text)
        pairs=[b.twins(raw[t],raw[t+12])for t in range(12)]
        for t,q in enumerate(pairs):charts["pairs"].append(dict(**tag,j=t,**q))
        score=reduce(rows,pairs)
        charts["summary"].append(dict(**tag,**score))
        charts["sources"].append(dict(**tag,writer=writer,tape=b.sha(stream),proof=b.stamp(result),
                 exam=b.sha(ex),repeat=b.sha(replay),alphabet=b.sha(alphabet),reader=b.sha(Path(__file__))))
        if s in ("homeroom","briar","tinker","breakwater"):
            print(s,i,a,*[score[k]for k in ("long","flag","flat","letters","dominant","max_run","ended")])
    assert charts["summary"]
    for table,entries in charts.items():
        for j in range(0,len(entries),480):
            report.output(f"outpour_{table}_{1+j//480:03d}.csv",entries[j:j+480])
    print(len(seen),"panels",len(charts["items"]),"responses checked")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)==3
    emit(*map(Path,sys.argv[1:]))
