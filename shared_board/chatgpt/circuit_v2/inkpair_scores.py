"""INKPAIR. Check two runs, score private drafts and publish anonymous counts.
Use python -I -B inkpair_scores.py INPUTS TRIALS and then
python -I -B inkpair_scores.py test from the project directory.
"""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inkpair as ip
import quillfoil as u
from quillfoil import c,report


def rules(natural,variants):
    diverge=natural["distinct"]
    both=natural["strict"]
    count=natural["names"]
    natural_pass=int(diverge>=16 and 4*both>=3*diverge and count>=4)
    eligible=natural["exact"]
    pen=variants["pen"]
    other=variants["complement"]
    specific=int(eligible>=12 and 10*pen["transfer"]>=7*eligible and
                 10*other["transfer"]<=3*eligible and pen["owner_lost"]<=2)
    return dict(free=natural_pass,eligible=eligible,pen=pen["transfer"],
                rest=other["transfer"],lost=pen["owner_lost"],specific=specific)


def summarize(t):
    result=defaultdict(list)
    book={u.head(v):v for v in u.official("items")}
    ledger={}
    histories={}
    def k(v):return (int(v["seed"]),v["group"],int(v["j"]),v["draft"])
    for item in t["drafts"]:
        key=k(item)
        i,g,j,arm=key
        assert key not in histories and arm in ip.DRAW
        row={n:int(v) for n,v in item.items() if n not in ("draft","group","story")}
        count=book[str(i),"taught",g,str(j)]
        if arm=="original":
            assert item["story"]==count["story"]
            for prop in ("listed","ended","words","form","event","sum4","named"):
                assert row[prop]==int(count[prop])
        assert row["named"]==int(row["identity"]>0) and len(item["story"])==64
        assert 0<=row["listed"]<=row["named"]<=1 and 0<=row["form"]<=row["ended"]<=1
        assert row["sum4"] in (0,1)and row["event"]in (0,1)
        histories[key]=row
    for item in t["answers"]:
        key=k(item)
        mode=item["version"]
        assert mode in ip.MODES and key in histories and (*key,mode)not in ledger
        ans,owner,blocked=[int(item[n])for n in ("reply","owner","blocked")]
        assert ans>=0 and owner in (0,1)and 0<=blocked<=24
        reply=int(ans and ans==histories[key]["identity"])
        if mode=="intact"and key[3]=="original":
            i,g,j,arm=key
            ref=book[str(i),"taught",g,str(j)]
            assert int(ref["remember"])==reply and int(ref["final"])==owner
        ledger[(*key,mode)]=(ans,owner,blocked,reply)
    assert len(histories)==len(t["runs"])*192>0 and len(ledger)==len(histories)*len(ip.MODES)
    earlier={v["seed"]:v for v in u.official("runs")}
    for study in t["runs"]:
        i=int(study["seed"])
        assert study["writer"]==earlier[str(i)]["writer"] and study["source"]==earlier[str(i)]["tape"]
        assert all(len(study[n])==64 for n in ("writer","exam","repeat","tapes","code","proof"))
        assert int(study["heat"])<86 and int(study["peak"])<=13*(2**29)
        assert all(0<=float(study[n])<3600 for n in ("first","second"))
        cells=[tuple((i,g,j,v) for v in ip.DRAW) for g in c.GROUPS for j in range(12)]
        assert len(cells)==96
        ids={histories[a]["identity"] for group in cells for a in group}-{0}
        assert sorted(ids)==list(range(1,len(ids)+1))
        for g in cells:
            for a,b in (g,g[::-1]):
                # The same emitted word can be correct for a and wrong for b.
                # Compare identity, owner and blocked count across the state swap.
                local,donated=ledger[*a,"intact"],ledger[*b,"all"]
                assert ledger[*a,"sham"]==local and local[:3]==donated[:3]
                assert donated[3]==int(bool(local[0])and local[0]==histories[b]["identity"])
                assert all(ledger[*a,m][0] in ids|{0} for m in ip.MODES)
        for arm in ip.DRAW:
            v=[a for g in cells for a in g if a[3]==arm]
            rec=sum(ledger[*a,"intact"][3]for a in v)
            result["outcomes"].append(dict(seed=i,draft=arm,n=len(v),
              **{n:sum(histories[a][n]for a in v)for n in
                 ("words","sum4","form","ended","named","listed","event","blocked")},
              exact=rec,owner=sum(ledger[*a,"intact"][1]for a in v)))
        name=lambda a:histories[a]["identity"]
        changed=[(a,b) for a,b in cells if name(a) and name(b) and name(a)!=name(b)]
        same=[(a,b)for a,b in cells if name(a)and name(a)==name(b)]
        live=lambda a:ledger[*a,"intact"][3]
        correct=[(a,b)for a,b in changed if live(a) and live(b)]
        complete=[g for g in correct if all(histories[a]["listed"] and histories[a]["ended"] for a in g)]
        natural=dict(seed=i,n=96,same=len(same),missing=96-len(changed)-len(same),distinct=len(changed),
          exact=len(correct),strict=len(complete),names=len({name(a) for g in complete for a in g}),
          both_sum=sum(all(histories[a]["sum4"] for a in g)for g in cells),
          both_owner=sum(all(ledger[*a,"intact"][1]for a in g)for g in cells),
          joint=sum(all(histories[a]["sum4"] and ledger[*a,"intact"][1]for a in g)for g in complete))
        result["natural"].append(natural)
        choices={}
        for mode in ip.MODES:
            def follows(g):
                a,b=g
                return int(ledger[*a,mode][0]==name(b) and ledger[*b,mode][0]==name(a))
            def keep(g):return int(all(ledger[*a,mode][3] for a in g))
            def change(rows,fl,from_,to_):
                return sum(ledger[*a,"intact"][fl]==from_ and ledger[*a,mode][fl]==to_ for g in rows for a in g)
            counts=dict(seed=i,mode=mode,n=192,different=len(changed),eligible=len(correct),
                both=sum(keep(g)for g in changed),switches=sum(follows(g)for g in changed),
                transfer=sum(follows(g)for g in correct),preserve=sum(keep(g)for g in correct),
                left=sum(ledger[*a,mode][0]==name(b)for a,b in correct),
                right=sum(ledger[*b,mode][0]==name(a)for a,b in correct),
                spoiled=change(cells,3,1,0),repaired=change(cells,3,0,1),
                same_spoiled=change(same,3,1,0),same_repaired=change(same,3,0,1),
                owner_lost=change(cells,1,1,0),owner_gained=change(cells,1,0,1),
                blocked=sum(ledger[*a,mode][2] for g in cells for a in g))
            assert counts["transfer"]+counts["preserve"]<=len(correct)
            choices[mode]=counts
            result["interventions"].append(counts)
        assert choices["intact"]["preserve"]==len(correct)==choices["all"]["transfer"]
        assert choices["pen"]["transfer"]==choices["complement"]["preserve"]
        result["tests"].append(dict(seed=i,**rules(natural,choices)))
    return result


def grade(seed,data,legal,tok):
    import fieldkit_grade as g
    labels={}
    drafts=[]
    answers=[]
    assert set(data)==set(c.GROUPS)
    for key in c.GROUPS:
        record=data[key]
        for name in ip.DRAW:
            runs=record[name]
            assert set(runs["replies"])==set(ip.MODES)
            stories=list(g.decode(runs["story"],tok,legal,768))
            sums=list(g.decode(runs["arithmetic"],tok,legal,12))
            assert len(stories)==len(sums)==12
            for j,(v,r)in enumerate(zip(stories,sums,strict=True)):
                q=c.create(j,key,"taught")
                tally,word=g.prose(q,v)
                identity=labels.setdefault(word,len(labels)+1) if word else 0
                drafts.append(dict(seed=seed,group=key,j=j,draft=name,story=c.stamp(v),identity=identity,
                        **{k:tally[k]for k in ("words","form","ended","named","listed","event")},
                        sum4=int(g.short(r,"4")or g.short(r,"four")),blocked=v["blocked"]+r["blocked"]))
            for mode in ip.MODES:
                other=record[ip.DRAW[1-ip.DRAW.index(name)]]["replies"]
                pair=runs["replies"][mode]
                if mode=="all":assert pair==other["intact"]
                if mode=="sham":assert pair==runs["replies"]["intact"]
                for j,(v,r)in enumerate(zip(*(g.decode(u,tok,legal,12) for u in pair),strict=True)):
                    q=c.create(j,key,"taught")
                    reply=g.earlier.short(v["text"])if v["reason"]=="end"else ""
                    answers.append((dict(seed=seed,group=key,j=j,draft=name,version=mode,
                               owner=g.short(r,q["person"]),blocked=v["blocked"]+r["blocked"]),reply))
    return drafts,[dict(row,reply=labels.get(ans,0))for row,ans in answers]


def emit(src,out):
    from fieldkit_scores import b,Tokenizer,load,both,sha,stamp
    cases=c.cases()
    assert c.check(cases)==ip.FIXED and c.stamp(c.stimuli(cases,b.encoder(src)))==ip.INPUTS
    tok=Tokenizer.from_file(str(src/"v2books/edition1/alphabet.json"))
    table=defaultdict(list)
    for i in (1,2,3):
        d=out/f"v2inkpair{i}"
        if not (d/"repeat.json").is_file():continue
        source=out/f"v2fieldkit{i}"
        before=both(source)[0]
        proof,_,heat=both(d)
        first,second=[load(d/(s+".json"))for s in ("exam","repeat")]
        assert proof["ref"]==before["ref"] and stamp(before)==proof["field"]
        assert proof["scripts"]==ip.scripts()and proof["clock"]==before["clock"]
        assert proof["signals"]==ip.INPUTS and proof["cases"]==ip.FIXED
        assert sha(d/"tapes.json")==proof["tapes"] and sha(source/"tapes.json")==before["tapes"]
        assert before["scripts"]==ip.base.scripts() and proof["layout"][-1][0]==128
        ip.p.spans(proof["layout"])
        template=load(source/"tapes.json")["taught"]
        data=load(d/"tapes.json")
        for key,v in data.items():ip.check_prior(v,template[key])
        legal=load(src/f"v2seafoldcourse{i}/queries.json")["legal"]
        assert stamp(legal)==proof["mask"]==before["mask"]
        drafts,items=grade(i,data,legal,tok)
        table["drafts"].extend(drafts)
        table["answers"].extend(items)
        table["runs"].append(dict(seed=i,writer=proof["ref"]["whole"],proof=stamp(proof),
            exam=sha(d/"exam.json"),repeat=sha(d/"repeat.json"),tapes=proof["tapes"],
            source=before["tapes"],code=stamp(proof["scripts"]),heat=heat,
            peak=max(first["peak"],second["peak"]),steps=proof["steps"],
            first=first["seconds"],second=second["seconds"]))
    table.update(summarize(table))
    for k,rows in table.items():
        for j in range(0,len(rows),480):
            report.output(f"inkpair_{k}_{1+j//480:03d}.csv",rows[j:j+480])
    print("INKPAIR",len(table["runs"]),"verified pairs of exams",len(table["answers"]),"follow-ups")


def test():
    table={k:list(u.read_file(p)for p in sorted((report.HERE/"metrics").glob(f"inkpair_{k}_???.csv")))
           for k in ("drafts","answers","runs","outcomes","natural","interventions","tests")}
    table={k:[r for batch in blocks for r in batch] for k,blocks in table.items()}
    for key,rows in summarize(table).items():
        assert [{k:str(v)for k,v in row.items()}for row in rows]==table[key]
    print("INKPAIR",len(table["answers"]),"answers verified")


def fixtures():
    x=dict(distinct=16,strict=12,names=4,exact=12)
    y=dict(pen=dict(transfer=9,owner_lost=2),complement=dict(transfer=3))
    assert rules(x,y)["free"]==rules(x,y)["specific"]==1
    assert not rules(dict(x,strict=11),y)["free"]
    assert not rules(dict(x,names=3),y)["free"]
    assert not rules(dict(x,exact=11),y)["specific"]
    assert not rules(x,dict(y,pen=dict(transfer=8,owner_lost=0)))["specific"]
    assert not rules(x,dict(y,pen=dict(transfer=9,owner_lost=3)))["specific"]
    assert not rules(x,dict(y,complement=dict(transfer=4)))["specific"]
    print("INKPAIR decision fixtures verified")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["test"]:test()
    elif sys.argv[1:]==["check"]:fixtures()
    else:assert len(sys.argv)==3;emit(*map(Path,sys.argv[1:]))
