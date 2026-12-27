"""GRAFTLINE, examine exact fragments of teaching situations in new work.

python -I -B graftline.py INPUTS TRIALS
No replay into the writer. Fragments and generated prose stay local.
"""
from pathlib import Path
import sys,re,hashlib,json
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import briar_scenes as b
import briar_prose as bp

PARTS=("known","people","items","both")
MODES=("free","self","given")
ACT=set(bp.VERBS.split())


def clean(text):
    return " ".join(re.findall("[a-z]+",text.lower()))


def lines(text):
    return [x for x in map(clean,re.split(r"[.!?]+",text))if x]


def find(text,card,truth):
    sentences=lines(text)
    worker=card["worker"].lower()
    other=card["other"].lower()
    tool=card["tool"].lower()
    seen=[]
    moved=[]
    occurred=[]
    for ident,entry in enumerate(b.PRACTICE):
        subject,item,_,action,result,_=entry
        first=clean(subject)
        purpose=clean(action)
        consequence=clean(result)
        for j,line in enumerate(sentences):
            padded=" "+line+" "
            if " "+first+" " in padded:seen.append((j,ident))
            if consequence==line:occurred.append((j,ident))
            phrase=" "+purpose+" "
            if phrase not in padded:continue
            start=padded.index(phrase)
            before=padded[:start].split()
            # At least an action verb and an intervening object (could be wrong).
            if not ACT.intersection(before[:-1]):continue
            proper=int(any(r[0]==j and r[2]==1 for r in truth))
            moved.append((j,ident,proper,int(before[-1]==item),int(before[-1]==tool),
                          int(worker in before and other not in before)))
    full=[(a,h,c,d,e,f)for a,h,c,d,e,f in moved if any(a<z and h==k for z,k in occurred)]
    different=any(a<z and h!=k for a,h,*_ in moved for z,k in occurred)
    same=any(g<h and m==k for g,m in seen for h,k,*rest in full)
    answer=sorted(full)[0][1]if full else -1
    return dict(setup=int(bool(seen)),old_action=int(bool(moved)),old_result=int(bool(occurred)),
                same=int(bool(full)),match=answer,
                sets=int(same),mixed=int(different),missing=int(not moved and not occurred),
                owned=int(any(x[2]for x in full)),old_tool=int(any(x[3]for x in full)),
                other_tool=int(any(not x[4]for x in full)),tool=int(any(x[4]for x in full)),
                worker=int(any(x[5]for x in full)),
                past_answers=len({x[1]for x in full}),scenes=len({x[1]for x in seen}),
                written=hashlib.sha256(text.encode("utf8")).hexdigest())


def sample():
    import briar_grade as g
    def key(q,a):
        return find(a,q,g.action(q,lines(a)))
    assert len(b.PRACTICE)==24 and len(b.RESERVED)==12
    assert not {scene[1]for scene in b.PRACTICE}.intersection(r[1]for r in b.RESERVED)
    checked=0
    for j,scene in enumerate(b.PRACTICE+b.RESERVED):
        subject,item,bad,action,result,effect=scene
        card=dict(worker="Dax",other="Mip",tool=item,bad=bad,verbs=bp.VERBS,effect=effect)
        old=j<24
        def present(person="Dax",current=item,consequence=result):
            return subject+". "+person+" used the "+current+" "+action+". "+consequence+"."
        base=key(card,present())
        assert base["sets"]==base["same"]==base["owned"]==base["old_tool"]==int(old)
        assert base["match"]==(j if old else -1)
        assert not key(card,subject+". "+effect+".")["same"]
        assert not key(card,result+". "+present(consequence="The end"))["same"]
        if old:
            for alternate in [present("Mip"),present(current="none")]:
                v=key(card,alternate)
                assert v["same"] and not v["owned"]
            v=key(card,present(consequence=b.PRACTICE[(j+1)%24][4]))
            assert v["mixed"]and not v["same"]
        checked+=1
    print("GRAFTLINE checked",checked,"templates, swaps, leading results and omissions",flush=True)


def emit(home,trial):
    from understory_scores import sha,stamp,load,both,u,b as vocab,Tokenizer
    import briar_grade as g
    import report
    import test_graftline_public as test
    sample()
    alphabet=home/"v2books/edition1/alphabet.json"
    tok=Tokenizer.from_file(str(alphabet))
    histories=u.c.examples()
    assert u.c.check(histories)==u.p.HISTORIES
    ids=vocab.encoder(home)
    data={k:u.c.make(histories[k],ids)for k in u.c.KINDS}
    assert u.c.s.digest(data)==u.p.SIGNALS and tuple(u.c.KINDS)==PARTS
    runs,observations=[],[]
    for i in (1,2,3):
        d=trial/f"v2understory{i}"
        if not(d/"repeat.json").is_file():continue
        earlier=both(trial/f"v2pilotlight{i}")[0]
        r=both(d)[0]
        assert r["ref"]==earlier["ref"]and r["ref"]["seed"]==i and r["ref"]["split"]=="whole"
        assert r["pilot"]==stamp(earlier)and r["scripts"]==u.scripts()
        assert r["tapes"]==sha(d/"tapes.json")
        tape=load(d/"tapes.json")
        headers=u.measure(tape,data,tok,earlier["decisions"])
        assert r["rows"]==headers
        program={f:sha(Path(__file__).with_name(f+".py")) for f in
                 ("graftline","test_graftline_public","briar_scenes","briar_prose","briar_grade")}
        runs.append(dict(seed=i,writer=r["ref"]["whole"],exam=sha(d/"exam.json"),repeat=sha(d/"repeat.json"),
                         raw=r["tapes"],rows=stamp(headers),program=stamp(program),vocabulary=sha(alphabet)))
        for v in headers:
            k,z,j,mode=tuple(v[key]for key in ("panel","z","j","mode"))
            if mode not in MODES:continue
            card=u.c.s.short(k,z)[j]
            body=""
            if v["valid"]:
                piece,stop=u.content(tape[k][str(z)][mode]["ids"][j])
                body=u.decode(tok,piece)
                if not stop:body=re.sub("[a-zA-Z]+$","",body)
                assert lines(body)==u.grade.sentences(body)
            acts=g.action(card,lines(body))
            assert int(any(a[2]==1 for a in acts))==v["right"]
            entry=find(body,card,acts)
            observations.append(dict(seed=i,panel=k,z=z,j=j,mode=mode,valid=v["valid"],row=stamp(v),
                                     right=v["right"],original_action=v["action"],event=v["event"],**entry))
    assert runs
    tables=test.recount(observations)
    for name,items in dict(runs=runs,items=observations,**tables).items():
        for j in range(0,len(items),288):report.output(f"graftline_{name}_{j//288+1:03d}.csv",items[j:j+288])
    for panel in tables["summary"]:
        if panel["mode"]=="free":
            print(*[panel[k]for k in ("seed","panel","setup","old_action","old_result","same",
                  "owned","old_tool","other_tool","sets","mixed","reversal","distinct","target")])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["test"]:sample()
    else:emit(*map(Path,sys.argv[1:]))
