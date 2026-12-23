"""VERBCLOCK. Frozen reading of timing observations and actually issued pieces.

No generator, no activation, no UI. The examiner checks only action prefixes
seen in practice. New, perfectly appropriate wording may receive no credit.
"""
from collections import defaultdict
import csv
from pathlib import Path
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer
import report
from dramaturgy import c,large,SEAL,code,root
from cuebook_wire import ARMS

H=report.DATA.resolve()
FAMILIES=("barebriefbase","onceballadlarge","bareequalres")


def vocabulary():
    book=defaultdict(set)
    for key,_,left,right,*rest in c.DEVICES:
        for s in (left,right):
            bits=c.words(s)
            prev=tuple(bits[:bits.index(key)])
            assert prev[-1]=="the" and len(prev)>=2
            book[prev].add(key)
    return book


STEMS=vocabulary()


def occurrences(sentence,key):
    words=list(re.finditer(r"[a-z]+",sentence.lower()))
    for j,row in enumerate(words):
        if row.group()!=key:continue
        before=[m.group() for m in words[max(j-8,0):j]]
        choices=[s for s in STEMS if len(s)<=len(before)and tuple(before[-len(s):])==s]
        if choices:
            stem=max(choices,key=len)
            yield row.start(),words[j-len(stem)].start(),int(key in STEMS[stem]),len(stem)
        else:yield row.start(),None,-1,0


def which(tok,text,ids,offset):
    """First piece containing the word's leading space, or its initial letter."""
    if offset and text[offset-1]==" ":offset-=1
    left,right=0,len(ids)
    while left<right:
        mid=(left+right)//2
        if len(tok.decode(ids[:mid+1]))>offset:right=mid
        else:left=mid+1
    if left>=len(ids):return -1
    earlier=tok.decode(ids[:left])
    here=tok.decode(ids[:left+1])
    if (not text.startswith(earlier) or not text.startswith(here)
            or not len(earlier)<=offset<len(here)):return -1
    return left


def features(tok,ids,levels,key):
    sentence=tok.decode(ids)
    seen=list(occurrences(sentence,key))
    out=dict(display=c.signature(sentence),first=-1,stem=-1,known=0,right=0,other=0,
             unknown=0,mentioned=int(bool(seen)),any_stem=int(any(x[2]==1 for x in seen)),
             exact=0,observed=0,late=0,earlier=0,pre=-1,on=-1,peak=-1,length=0)
    if not seen:return out
    loc,lead,correct,n=seen[0]
    m=which(tok,sentence,ids,loc)
    out.update(first=m,known=int(correct>=0),right=int(correct==1),other=int(correct==0),
               unknown=int(correct<0),length=n)
    if m<0 or lead is None:return out
    a=which(tok,sentence,ids,lead)
    out["stem"]=a
    if not 0<=a<m:return out
    out["exact"]=1
    if levels is None:return out
    window=[z[3]for z in levels[a:m+1]]
    on=window[-1]
    peak=max(window[:-1])
    out.update(observed=1,pre=window[0],peak=peak,on=on,late=int(on>=5000 and peak<5000),
               earlier=int(peak>=5000))
    return out


def load_story(home,proof,form,d,b,arm):
    name=f"{form}_{d}_{b}.json"
    p=home/(arm+"_"+name)
    assert code(p)==proof["results"][arm][name]
    return report.read(p.relative_to(H))


def actual(file,t,arm):
    line=file["output"]["story"]["ids"][t]
    n=line.index(3) if 3 in line else len(line)
    assert all(x==-1 for x in line[n+1:])and (n<len(line)or n==192)
    assert all(8<=x<4096 for x in line[:n])
    gates=None
    if arm!="off":
        gates=file["trace"]["story"]["gates"][t][:n]
        assert len(gates)==n and all(len(a)==5 and abs(sum(a)-10000)<=2 for a in gates)
    return [v-8 for v in line[:n]],gates


def readout():
    prefix=report.HERE/"metrics"
    data={}
    for p in sorted(prefix.glob("dramaturgy_stories_*.csv")):
        with p.open(encoding="utf8",newline="")as f:
            for z in csv.DictReader(f):
                key=z["author"],int(z["seed"]),z["form"],int(z["j"]),int(z["change"]),z["arm"]
                assert key not in data
                data[key]=z
    return data


SUMS=("known","right","other","unknown","mentioned","any_stem","exact","observed","late",
      "earlier","facts","checked","broader","use_any","same_before","compatibility_flip","wrong_same")


def study(tok,home,fit,proof,story):
    a,i=fit
    for form in c.FORMS:
        for d in range(4):
            for block in (0,1):
                inputs={arm:load_story(home,proof,form,d,block,arm)for arm in ARMS}
                for t in range(12):
                    j=block*12+t
                    case=c.trial(form,j,*c.DIRECTIONS[d])
                    donor=c.trial(form,j,*c.DIRECTIONS[d^1])
                    assert case["other"]==donor["tool"]
                    actuals={k:actual(v,t,k)for k,v in inputs.items()}
                    for arm,(ids,gates)in actuals.items():
                        original=story[a,i,form,j,d,arm]
                        x=features(tok,ids,gates,case["tool"])
                        assert x["display"]==original["content"]
                        same=changed=bad=0
                        m=x["first"]
                        if arm=="learned"and x["exact"]:
                            exchanged=actuals["exchange"][0]
                            y=features(tok,exchanged,None,donor["tool"])
                            # Require byte-identical story prefix up to the
                            # changed word with that exact same action.
                            same=int(y["exact"]and y["first"]==m and y["stem"]==x["stem"]and
                                     ids[:m]==exchanged[:m]and ids!=exchanged and
                                     tok.decode(ids[:m])==tok.decode(exchanged[:m]))
                            changed=same*int(x["right"]!=y["right"])
                            bad=same*x["other"]
                        yield dict(author=a,seed=i,arm=arm,form=form,j=j,change=d,**x,
                            facts=int(original["facts"]),checked=int(original["checked"]),
                            broader=x["any_stem"]*int(original["consistent"]),
                            use_any=x["any_stem"]*int(original["facts"]),
                            same_before=same,compatibility_flip=changed,wrong_same=bad)


def emit():
    sub=H/"v2books/edition1/alphabet.json"
    assert code(sub)==SEAL
    tok=Tokenizer.from_file(str(sub))
    known=readout()
    rows=[]
    totals=[]
    for actor,i in sorted(set(k[:2]for k in known)):
        p=large(H,i)if actor=="onceballadlarge"else H/("v2cuebook"+actor+str(i))
        if actor=="onceballadlarge":
            assert (root(H,i)/"marks.json").is_file()
        proof=report.read((p/"exam.json").relative_to(H))["proof"]
        assert proof==report.read((p/"replay.json").relative_to(H))["proof"]
        data=list(study(tok,p,(actor,i),proof,known))
        assert len(data)==768
        rows.extend(data)
        for arm in ARMS:
            for f in c.FORMS:
                pack=[u for u in data if u["arm"]==arm and u["form"]==f]
                assert len(pack)==96
                total={k:sum(u[k]for u in pack)for k in SUMS}
                def avg(k):
                    vals=[v[k]for v in pack if v["observed"]]
                    return sum(vals)/len(vals)/10000 if vals else ""
                totals.append(dict(author=actor,seed=i,arm=arm,form=f,n=len(pack),**total,
                             mean_at_action=avg("pre"),mean_at_item=avg("on")))
    for name,grid in (("stories",rows),("counts",totals)):
        for j in range(0,len(grid),2000):
            report.output("verbclock_%s_%02d.csv"%(name,1+j//2000),grid[j:j+2000])


if __name__=="__main__":emit()
