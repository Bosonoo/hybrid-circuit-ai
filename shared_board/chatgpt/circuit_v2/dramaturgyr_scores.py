"""DRAMATURGYR. A narrower integrity check and a single masked reader, offline."""
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer
import report
import dramaturgyr as d
from dramaturgyr import c,code
from cuebookr_wire import ARMS
import incharacter_grade as grade

H=report.DATA.resolve()
FAMILIES=("barebriefbase","onceballadlarge","bareequalres")


def grade_action(ref,story):
    text=story["text"]
    w=c.words(text)
    block=" "+" ".join(w)+" "
    device=c.DEVICES[ref["d"]]
    terms=[c.words(a)[0] for a in device[2:4]]
    present=lambda q:(" "+" ".join(c.words(q))+" ") in block
    verb=int(any(present(v+" the "+device[0])for v in terms))
    clause=int(any(present(a)for a in device[2:4]))
    outcome=int(any(" ".join(c.words(a)) in grade.sentences(text)for a in device[4:]))
    old=c.story(ref,story)
    terms_seen=set(w)
    groups=tuple(sum(z[j]in terms_seen for z in pool) for pool,j in
                ((c.JOBS,0),(c.JOBS,1),(c.DEVICES,0),(c.DEVICES,1)))
    strict=int(old["success"] and max(groups)==1)
    label=int(old["structure"]*old["role"]*old["tool"]*old["signal"])
    action=verb*label
    return dict(verb=verb,phrase=clause,consequence=outcome,facts=label,applied=action,
                original=old["success"],consistent=strict,checked=strict*verb,
                job=old["role"],item=old["tool"],signal=old["signal"])


def mechanical(folder,tok,reference):
    get=lambda p:report.read(p.relative_to(H))
    info=get(folder/"exam.json")["proof"]
    assert get(folder/"replay.json")["proof"]==info
    _,lines,grams,_=reference
    for arm in ARMS:
        for form in c.FORMS:
            for k in range(4):
                for b in (0,1):
                    name=f"{form}_{k}_{b}.json"
                    path=folder/(arm+"_"+name)
                    assert code(path)==info["results"][arm][name]
                    q=get(path)["output"]["story"]
                    for t,pieces in enumerate(q["ids"]):
                        j=t+b*12
                        assert 0<=j<24
                        ids=pieces[:pieces.index(3)]if 3 in pieces else pieces
                        assert len(ids)==192 or len(ids)<192 and pieces[len(ids)]==3
                        assert all(8<=v<4096 for v in ids)
                        text=tok.decode([x-8 for x in ids])
                        story=dict(ids=ids,reason="end" if len(ids)<192 else "limit",text=text,blocked=q["bad"][t])
                        target=c.trial(form,j,*c.DIRECTIONS[k])
                        donor=c.trial(form,j,*c.DIRECTIONS[k^1])
                        actual=grade_action(target,story)
                        twin=grade_action(donor,story)
                        sent=grade.sentences(text)
                        chains=grade.ngrams(text,6)
                        yield dict(arm=arm,form=form,j=j,change=k,content=c.signature(text),**actual,
                            twin_checked=twin["checked"],twin_applied=twin["applied"],twin_facts=twin["facts"],
                            lines=len(sent),practised=sum(s in lines for s in sent),
                            spans=len(chains),shared=sum(g in grams for g in chains))


def emit():
    tables=defaultdict(list)
    book=H/"v2books/edition1/alphabet.json"
    assert code(book)==d.SEAL
    tok=Tokenizer.from_file(str(book))
    for i in (1,2,3):
        root=d.root(H,i)
        if not (root/"seal.json").exists():continue
        get=lambda p:report.read(p.relative_to(H))
        seal=get(root/"seal.json")
        assert seal["order"]==code(root/"order.json")and seal["sites"]==c.signature(d.SITES)
        tables["seals"].append(dict(seed=i,protocol=code(root/"seal.json"),**{k:seal[k]for k in ("sites","order","scale")}))
        reference=grade.corpus(i)
        for author in FAMILIES:
            big=author=="onceballadlarge"
            p=d.large(H,i)if big else H/("v2cuebookr"+author+str(i))
            if not(p/"replay.json").exists():continue
            if big and not(root/"marks.json").exists():continue
            docs=list(mechanical(p,tok,reference))
            lookup={(z["arm"],z["form"],z["j"],z["change"]):z for z in docs}
            assert len(docs)==len(lookup)==768
            key=dict(seed=i,author=author)
            tables["stories"].extend(dict(**key,**x)for x in docs)
            for arm in ARMS:
                for form in c.FORMS:
                    batch=[z for z in docs if z["arm"]==arm and z["form"]==form]
                    total={k:sum(r[k]for r in batch) for k,v in batch[0].items()if type(v)==int and k not in ("j","change")}
                    assert len(batch)==96
                    tables["summary"].append(dict(**key,arm=arm,form=form,n=96,**total))
            if not big:continue
            order=d.ordering(H,i)
            marks=get(root/"marks.json")
            assert marks["seal"]==code(root/"seal.json")and len(marks["ratings"])==24
            by={}
            same={}
            for z in marks["ratings"]:
                g,ix=z["site"],z["blind"]
                label=order[g][ix]
                f,j,k=d.SITES[g]
                assert lookup[label,f,j,k]["content"]==z["content"]
                vals=[z[n] for n in d.DIM]
                assert all(type(n)==int and n in (0,1,2)for n in vals)
                assert same.setdefault((g,z["content"]),vals)==vals
                score=sum(vals)
                by[g,label]=score
                tables["reader"].append(dict(**key,arm=label,form=f,j=j,change=k,**z,total=score))
            assert len(by)==24
            for other in ("base","permuted","exchange"):
                gaps=[by[g,"linked"]-by[g,other]for g in range(6)]
                wins=sum(v>0 for v in gaps)
                status=dict(seed=i,against=other,fixed=wins,lost=sum(v<0 for v in gaps),same=gaps.count(0),
                            delta=sum(gaps))
                tables["comparisons"].append(status)
    for k,rows in tables.items():
        for j in range(0,len(rows),2400):
            report.output("dramaturgyr_%s_%02d.csv"%(k,1+j//2400),rows[j:j+2400])


if __name__=="__main__":emit()
