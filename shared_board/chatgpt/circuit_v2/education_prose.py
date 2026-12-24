"""Follow-up on registered fixed story comparisons. Private words, public counts."""
from pathlib import Path
import sys
import random
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from education_scores import r, read, sha, HOME, b, w, report, d, e, np
from test_education_public import table
from tokenizers import Tokenizer


def from_practice(seed,arm,tok):
    folder=Path(f"v2worldschool{seed}")/arm
    old=read(folder/"course.json")
    assert old["data"]["x.i16"]==w.digest(HOME/folder/"x.i16")
    xs=np.fromfile(HOME/folder/"x.i16",dtype="<i2").reshape(1000,12,256)
    labels=read(folder/"labels.json")
    assert sha(folder/"labels.json")==old["data"]["labels.json"]
    examples=[]
    for t,x in enumerate(xs):
        if t%100==0:
            rng=random.Random(b.m.SALT+917*seed+t//100)
            rng.sample(range(100),100)
        order=list(range(12))
        rng.shuffle(order)
        pair=[]
        for row in [x[order.index(index)]for index in (0,1)]:
            seq=row[:np.flatnonzero(row==3)[-1]+1]
            assert (seq==1).sum()==(seq==2).sum()==4
            starts=np.flatnonzero((seq==1)|(seq==2))+1
            stops=np.flatnonzero(seq==3)
            text=[tok.decode((seq[p:q]-8).tolist())for p,q in zip(starts,stops,strict=True)]
            pair.append(list(zip(text[::2],text[1::2],strict=True)))
            examples.append(text[5])
        assert b.seal(sorted(pair))==labels["draft"][t][0]
    assert len(examples)==2000
    return (set(" ".join(r.score.c.words(s))for s in examples),
            set(z for s in examples for z in r.score.grade.sentences(s)),
            set(z for s in examples for z in r.score.grade.ngrams(s,6)))


def directory(i,a):
    return Path(f"v2blueleaf{i}" if a in d.FILES else f"v2worldschool{i}")/a


def voices(row,tok,mask):
    a,i,n=row["arm"],row["seed"],row["step"]
    folder=directory(i,a)
    tape=folder/f"eval{n}_responses.json"
    evidence=read(tape)
    assert sha(tape)==row["source"] and w.stamp(evidence)==row["proof"]
    assert w.digest(HOME/folder/f"eval{n}_repeat.json")==row["again"]
    cases=r.c.earlier()+r.c.fresh()
    groups=defaultdict(list)
    for k,chunk in evidence["items"].items():
        m=int(k)
        if m>=24:continue
        trial=cases[12*m]
        split=trial["key"]+"_"+trial["mode"]
        which,=[j for j,z in enumerate(trial["turns"])if z[0]=="story"]
        answers=r.decode(chunk["trace"][which],tok,mask,192)
        for voice,proof in zip(answers,chunk["rows"],strict=True):
            assert w.stamp(voice["ids"])==proof["story_hash"]
            text=voice["text"]
            words=r.score.c.words(text)
            lines=r.score.grade.sentences(text)
            assert len(lines)==proof["lines"]and len(words)==proof["words"]
            groups[split].append((" ".join(words),lines,r.score.grade.ngrams(text,6),voice["reason"]=="end"))
    assert all(len(group)==48 for group in groups.values())
    return groups


def emit():
    tok=Tokenizer.from_file(str(HOME/"v2books/edition1/alphabet.json"))
    rows=[]
    for i in (1,2,3):
        runs=[q for q in table("exams")if q["seed"]==i]
        if not runs:continue
        mask=read(Path(f"v2seafoldcourse{i}")/"queries.json")["legal"]
        stories=[(z,voices(z,tok,mask))for z in runs]
        for ref in ("own","next",*b.ARMS):
            if ref in b.ARMS:
                t=from_practice(i,ref,tok)
                bound=2000
            else:
                seed=i if ref=="own"else i%3+1
                deck=read(Path(f"v2foreshadow{seed}")/"deck.json")
                t=r.score.views(seed,deck["stories"])
                bound=3584
            pool,seen,phrases=t
            for z,writing in stories:
                for panel,records in sorted(writing.items()):
                    text,lines,grams,stop=zip(*records,strict=True)
                    one=[s for group in lines for s in group]
                    six=[q for group in grams for q in group]
                    rows.append(dict(seed=i,arm=z["arm"],step=z["step"],panel=panel,reference=ref,
                        reference_size=bound,unique_reference=len(pool),visits=len(text),stopped=sum(stop),
                        empty=text.count(""),different=len(set(text)-{""}),whole=sum(bool(a)and a in pool for a in text),
                        sentences=len(one),shared=sum(s in seen for s in one),distinct=len(set(one)),
                        repeated=sum(len(q)-len(set(q))for q in lines),grams=len(six),
                        shared_six=sum(q in phrases for q in six),tape=z["source"]))
            del t,pool,seen,phrases
    for j in range(0,len(rows),800):
        report.output("education_prose_%03d.csv"%(j//800+1),rows[j:j+800])
    print("EDUCATION repetition",len(rows))
    for v in rows:
        if v["panel"]=="legacy_return"and v["reference"]=="own":
            print(v["seed"],v["arm"],v["step"],v["different"],v["whole"],v["shared"],v["sentences"],v["repeated"])


if __name__=="__main__":emit()
