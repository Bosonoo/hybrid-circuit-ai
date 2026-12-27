"""LINEBIND. Post-hoc structural diagnosis on verified conversational writer outputs.

The printed story and dictionary remain private. No language model, data download,
training, expert judgement or feedback to the writer. Use test_linebind.py first.
"""
from pathlib import Path
import json,sys,re,hashlib
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import booklens as b, tinker_cases as tc, report

WIDTH=8
SLICES=('all','first','second','third','fourth','last',*(f'part{j}'for j in range(5)))
GROUPS=('all','long','aligned')
DATA=('briar','tinker')
CONTROLS=('briar','fixed','varied')


def course(kind,i):
    assert kind in CONTROLS and i in (1,2,3)
    for q in range(1024):
        lessons=b.briar.pair(i,q) if kind=='briar' else tc.pair(i,q,kind)
        assert len(lessons)==2
        for turns,idx,_,*rest in lessons:
            yield ' '.join(t[0] for t in turns[:idx+1]),turns[idx][1]


def windows(words):
    for j in range(len(words)-WIDTH+1):
        yield tuple(words[j:j+WIDTH])


def reference(pairs):
    lex,ng=set(),set()
    for _,t in pairs:
        words=b.c.words(t)
        lex.update(words)
        ng.update(windows(words))
    return lex,ng


def flags(words,ref):
    ev=[0]*len(words)
    dup=[0]*len(words)
    seen=set()
    for j,v in enumerate(windows(words)):
        if v in ref:ev[j:j+WIDTH]=[1]*WIDTH
        if v in seen:dup[j:j+WIDTH]=[1]*WIDTH
        seen.add(v)
    return ev,dup


def parts(text):
    pp=[v for line in re.split(r"\n[ \t\r]*\n+",text) if (v:=b.c.words(line))]
    words=[x for row in pp for x in row]
    assert words==b.c.words(text)
    ranges=[range(len(words))]
    a=0
    for j in range(4):
        n=len(pp[j]) if j<len(pp) else 0
        ranges.append(range(a,a+n))
        a+=n
    ranges.append(range(len(words)-len(pp[-1]),len(words)) if pp else range(0))
    split=[len(words)*j//5 for j in range(6)]
    ranges.extend(range(x,y)for x,y in zip(split,split[1:]))
    assert sum(map(len,ranges[-5:]))==len(words)
    return len(pp),words,dict(zip(SLICES,ranges,strict=True))


def text_profile(t,request,card,ref):
    n,words,spans=parts(t)
    lex,ng=ref
    hits,twice=flags(words,ng)
    skip=set(b.c.words(request))
    other=[int(x not in skip and x not in lex)for x in words]
    # The full passage may contain a copied sequence spanning two paragraphs.
    # Token coverage is independent of which segment receives the token.
    out={}
    for label,idx in spans.items():
        have={words[j]for j in idx}
        values={f'has_{k}':int(card is not None and card[k].lower() in have)
                for k in ('worker','other','tool','bad','effect')}
        out[label]=dict(present=int(bool(idx)),words=len(idx),covered=sum(hits[j]for j in idx),
                        duplicate=sum(twice[j]for j in idx),unlisted=sum(other[j]for j in idx),
                        **values)
    return n,out


def describe(sources,reference):
    quantities=defaultdict(Counter)
    sample=Counter()
    for question,text,card,stop,hit in sources:
        n,doc=text_profile(text,question,card,reference)
        for g,keep in zip(GROUPS,(True,stop and doc['all']['words']>=300,
                                     stop and doc['all']['words']>=300 and n>=5),strict=True):
            if not keep:continue
            sample[g]+=1
            for label,m in doc.items():
                quantities[g,label].update(dict(m,causal=hit))
    zero=text_profile('','',None,reference)[1]['all']
    return [dict(group=g,part=l,stories=sample[g],**dict(dict(zero,causal=0),**quantities[g,l]))
            for g in GROUPS for l in SLICES]


def witness(data,k,z,j,card,record,tok):
    text,ids,stop=b.extract(data['story'][0],j,tok)
    assert record.get('swap',record.get('z'))==z and record['j']==j
    assert b.stamp(ids)==record['fingerprint'] and int(record["ended"])==stop
    assert len(b.c.words(text))==record["words"]
    return ' '.join(card['story'][int(k=='alone' or k in tc.PANELS):2]),text,card,stop,record['cause']


def checks(d,proof,k,tok):
    suite=[]
    evidence=[]
    if k in tc.PANELS:
        for z in (0,1):
            doc=proof['extended']['samples'][k+str(z)]
            f=d/(k+str(z)+'_extra.json')
            assert b.sha(f)==doc['raw']
            data=json.loads(f.read_bytes())['long']
            evidence.append(doc['raw'])
            for j,card in enumerate(tc.panel(k,z)):
                suite.append(witness(data,k,z,j,card,doc['rows'][j],tok))
    else:
        doc=proof['stories'][k]
        f=d/(k+'_voices.json')
        assert b.sha(f)==doc['file']
        data=json.loads(f.read_bytes())
        assert b.stamp(data)==doc['contents']
        evidence.append(doc['file'])
        for z,cards in enumerate(b.worlds(k)[1]):
            for j,card in enumerate(cards):
                suite.append(witness(data[str(z)],k,z,j,card,doc['items'][12*z+j],tok))
    assert len(suite)==24
    return suite,b.stamp(evidence)


def decision(rows,control):
    from fractions import Fraction
    def dip(data):
        by={r['part']:r for r in data if r['group']=='aligned'}
        assert len(by)==len(SLICES)
        if by['all']['stories']<12:return None
        def value(key):
            x=by[key]
            assert x['present']==x['stories'] and x['words']
            return Fraction(x['covered'],x['words'])
        return min(value('first'),value('last'))-value('fourth')
    d=dip(rows)
    prior=dip(control)
    assert prior is not None
    return dict(eligible=int(d is not None),dip_bp=round(10000*(d or 0)),
                ref_bp=round(10000*prior),
                strong=int(d is not None and d>=Fraction(20,100)and d-prior>=Fraction(15,100)))


def emit(h,o):
    from tokenizers import Tokenizer
    assert h.is_dir() and o.is_dir()and all(not(v/'.git').exists() for r in (h,o)for v in (r,*r.parents))
    alph=h/'v2books/edition1/alphabet.json'
    tok=Tokenizer.from_file(str(alph))
    tabs=defaultdict(list)
    for i in (1,2,3):
        cache={}
        for study,arms in [('briar',('parent','whole','short','emphasis')),
                           ('tinker',('parent','fixed','varied'))]:
            for arm in arms:
                d=o/f'v2{study}_eval{i}'/arm
                if not (d/'repeat.json').exists():continue
                s,r=[json.loads((d/(p+'.json')).read_bytes())['proof']for p in ('exam','repeat')]
                assert s==r and s['ref']['seed']==i and s['ref']['split']==arm
                # Use equal-sized courses. Compare all TINKER endpoints against
                # both fixed and varied reference decks, including the parent.
                for kind in (('briar',)if study=='briar' else ('fixed','varied')):
                    if kind not in cache:
                        ref=reference(course(kind,i%3+1))
                        ctl=describe(((q,t,None,1,0)for q,t in course(kind,i)),ref)
                        assert ctl[0]['stories']==2048
                        tabs['reference'].extend(dict(seed=i,book=kind,**a)for a in ctl)
                        cache[kind]=(ref,ctl)
                    ref,ctl=cache[kind]
                    for k in ('fire','new','alone')+(tc.PANELS if study=='tinker'else ()):
                        source,dig=checks(d,s,k,tok)
                        tag=dict(seed=i,study=study,arm=arm,book=kind,deck=k)
                        observed=describe(source,ref)
                        tabs['part'].extend(dict(**tag,**row)for row in observed)
                        tabs['cases'].append(dict(**tag,**decision(observed,ctl),
                             writer=s['ref']['whole'],voices=dig,proof=b.stamp(s),alphabet=b.sha(alph),
                             reader=b.sha(Path(__file__))))
                        if k in ('fire','left')and arm!='parent':
                            print('LINEBIND',*tag.values(),decision(observed,ctl),flush=True)
    assert tabs['cases']
    for k,v in tabs.items():
        for at in range(0,len(v),480):
            report.output(f'linebind_{k}_{1+at//480:03d}.csv',v[at:at+480])
    print('LINEBIND',len(tabs['cases']),'verified comparisons')


if __name__=='__main__':
    assert sys.flags.isolated and not sys.flags.optimize
    emit(*map(Path,sys.argv[1:]))
