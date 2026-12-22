"""NOVELLINE. A mechanical challenge to the interpretation of a successful continuation.

Analyse private answers in place. Export outcomes, lengths, integer template
indices and hashes only. No word, phrase or story is sent to the reader.
"""
from collections import defaultdict
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import autograph_course as lesson
import flydesk_scores as old
import flydeskr_run as revised
from flydesk_scores import task,key,signature,report,digest,read

H=report.DATA
RULES=lesson.FIRST+lesson.NEXT
LABELS=("original","revised")
WORD=re.compile("[a-z]+(?:'[a-z]+)*")


def lex(text):
    return tuple(WORD.findall(text.lower()))


def blocks(x):
    return [x[j:j+3] for j in range(len(x)-2)]


def novel(text,prior,name,job,item):
    values=(name.lower(),job.lower(),item.lower())
    def code(x):
        return tuple(values.index(z) if z in values else z for z in x)
    line=lex(text)
    present=lex(prior)
    real=[lex(t.format(n=name,j=job,o=item)) for t in RULES]
    slot=[lex(t.format(n="lead",j="role",o="thing")) for t in RULES]
    slot=[tuple(("lead","role","thing").index(x) if x in ("lead","role","thing") else x for x in u)
          for u in slot]
    actual=code(line)
    # Trigrams are counted at each answer position, at most once per frame and position.
    grams=blocks(actual)
    overlap=[sum(tri in set(blocks(pattern)) for tri in grams) for pattern in slot]
    shared=max(overlap)
    copied=int(bool(line) and line==present)
    exact=real.index(line)+1 if name and line in real else 0
    frame=slot.index(actual)+1 if name and actual in slot else 0
    extra=len(set(line)-set(present)-set(values))
    fresh=int(bool(name and grams) and not (copied or frame or exact) and extra>=2 and 2*shared<=len(grams))
    return dict(words=len(line),copy=copied,pattern=exact,form_id=frame,
           exact=int(bool(exact)),known=int(bool(frame)),next_match=int(exact>len(lesson.FIRST)),
           grams=len(grams),shared=shared,added=extra,unfamiliar=fresh)


def tally(units):
    f="sent passed copied exact frame next_match strong transfer changed_slot same_tail one_exact both_exact original_frame other_frame novel_pair"
    return dict(n=len(units),**{k:sum(r[k] for r in units) for k in f.split()})


def one(table,program,a,i,j,doc):
    actions,entries,_=old.count(doc,a,i,j)
    q=task.row(j,0)
    starts=[doc[key(d,"intro")] for d in task.SAMPLES]
    names=[task.author(q,x["text"],x["receipt"]) for x in starts]
    combined=[]
    for d in task.SAMPLES:
        meta=dict(program=program,actor=a,seed=i,j=j,draw=d,start=q["mode"])
        texts={}
        scores={}
        for x in actions:
            if x["phase"]!="write" or x["draw"]!=d:
                continue
            k=x["arm"]
            opposite=k=="swap"
            role=1-d if opposite else d
            tape=doc[key(d,"write",k)]
            word=tape["text"]
            starter=starts[role]["text"]
            marks=novel(word,starter,names[role],q["job"],q["item"])
            row=dict(**meta,arm=k,own=x["success"],other=x["rival"],asked=x["request"],
              submitted=x["submitted"],seen=x["view"],**marks,reply=x["output"],
              origin=starts[role]["receipt"]["output"],evidence=x["moved"])
            scores[k]=row
            texts[k]=lex(word)
            table["answers"].append(row)
        info=entries[d]
        assert info["draw"]==d
        assert not scores or set(scores)==set(task.BRANCH)
        sent=int("own" in scores and scores["own"]["submitted"])
        strict=info["write_strict"]
        same=int(bool(sent and texts["own"] and texts["swap"] and
                      texts["own"][1:]==texts["swap"][1:]))
        direct=scores.get("own",{})
        left=direct.get("exact",0)
        right=scores.get("swap",{}).get("exact",0)
        fresh=int(strict and direct["unfamiliar"] and scores["swap"]["unfamiliar"])
        yes=info["write_own"]
        different=int(bool(sent and texts["own"] and texts["swap"] and texts["own"][0]!=texts["swap"][0]))
        combined.append(dict(**meta,sent=sent,passed=yes,copied=yes*direct.get("copy",0),
             exact=yes*left,frame=yes*direct.get("known",0),next_match=yes*direct.get("next_match",0),
             strong=strict,transfer=info["write_fixed"],changed_slot=strict*different,
             same_tail=strict*same,one_exact=strict*int(bool(left or right)),
             both_exact=strict*left*right,original_frame=strict*left,
             other_frame=strict*right,novel_pair=fresh))
    return combined


def inspect(table,module,program,a,i):
    p=module.folder(H,a,i)
    if not (p/"settings.json").exists():
        return
    def get(f):
        return report.read(f.relative_to(H))
    cfg=get(p/"settings.json")
    assert all(cfg[k]==v for k,v in module.spec(H,a,i).items())
    sign=[]
    cases=[]
    for j in task.VISITS:
        file=p/("pair"+str(j)+".json")
        if not file.exists():
            break
        receipt,doc=old.extract(H,a,i,j,cfg,get,module)
        sign.append(digest(file))
        cases.extend(one(table,program,a,i,j,doc))
    if not cases:
        return
    complete=int(len(sign)==len(task.VISITS))
    restored=int((p/"restart.json").is_file() and complete)
    if restored:
        assert get(p/"restart.json")==dict(config=digest(p/"settings.json"),checks=sign,restored=1)
        assert get(p/"result.json")==dict(config=digest(p/"settings.json"),checks=sign,restored=0)
    table["cases"].extend(cases)
    all_results=tally(cases)
    sentence=tally([r for r in cases if r["start"]=="sentence"])
    passed=int(restored and all_results["novel_pair"]>=2 and sentence["novel_pair"]>=1)
    for k in ("all","sentence","name"):
        part=[r for r in cases if k=="all" or r["start"]==k]
        table["summary"].append(dict(program=program,actor=a,seed=i,start=k,
            complete=complete,restarted=restored,qualified=passed,**tally(part),results=signature(part),
            materials=signature([RULES,WORD.pattern]),source=signature(sign)))


def emit():
    t=defaultdict(list)
    for program,module in zip(LABELS,(old.study,revised),strict=True):
        for i in task.SEEDS:
            for a in task.ACTORS:
                inspect(t,module,program,a,i)
    for name,s in t.items():
        for index in range(0,len(s),1400):
            filename="novelline_"+name+"_%02d.csv"%(1+index//1400)
            report.output(filename,s[index:index+1400])
            assert (report.HERE/"metrics"/filename).stat().st_size<940000
    print("NOVELLINE",len(t["answers"]),len(t["summary"]))


if __name__=="__main__":
    emit()
