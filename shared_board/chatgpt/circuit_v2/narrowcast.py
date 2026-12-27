"""NARROWCAST • how much vocabulary is actually used after learning routes?"""
from pathlib import Path
import sys,re,json
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from booklens import sha,stamp
import tramline_cases as tr
import report


def pair(folder,prefix=''):
    docs=[]
    for phase in ('exam','repeat'):
        f=folder/(prefix+phase+'.json')
        docs.append(json.loads(f.read_bytes())['proof'])
    assert docs[0]==docs[1]
    return docs[0]


class Tally:
    def __init__(self,stations):
        self.stations=set(stations)
        self.seen=set()
        self.rows=Counter(dict(attempts=0,stop=0,letter=0,single=0,other=0,events=0,letters=0,blocked=0))

    def add(self,trace,j,mark=None):
        v=trace["ids"][j]
        assert v and isinstance(v,list)
        n=v.index(3) if 3 in v else len(v)
        assert all(8<=q<4096 for q in v[:n])and all(q==-1 for q in v[n+1:])
        if mark is not None:
            assert mark['length']==n and mark['limit']==(n==len(v))
        letter=bool(n)and v[0]in self.stations
        self.seen.update(v[:n])
        self.rows.update(attempts=1,stop=int(n==0),letter=int(letter),
                         single=int(letter and n==1 and len(v)>1),other=int(n>0 and not letter),
                         events=n,letters=sum(t in self.stations for t in v[:n]),
                         blocked=trace['bad'][j])

    def total(self):
        t=dict(self.rows,distinct=len(self.seen),distinct_outside=len(self.seen-self.stations))
        assert t['attempts']==t['stop']+t['letter']+t['other']
        assert t['single']<=t['letter']<=t['letters']<=t['events']
        return t


def score(letters,visits,fire):
    bins=('positive','wrong','right','first','later','quiet','lead','story','decline')
    counts={k:Tally(letters)for k in bins}
    assert len(visits)==16
    for group in visits.values():
        assert len(group['rows'])==12
        for j,w in enumerate(group['rows']):
            for m,(trace,flag) in enumerate(zip(group['trace'],w['marks'],strict=True)):
                labels=('quiet',)if flag['quiet']else (
                    'positive','right'if flag['exact']else 'wrong','first'if m==0 else 'later')
                for label in labels:counts[label].add(trace,j,flag)
    for z in ('0','1'):
        data=fire[z]
        for j in range(12):
            for label,d in (('lead',data['first']),('story',data['story'][0]),('decline',data['discuss'][0])):
                counts[label].add(d,j)
    return {k:t.total()for k,t in counts.items()}


def returns(h,o,i):
    parent=h/f'v2blueleaf{i}'/'parent'
    campus=h/f'v2campfire{i}'/'parent0'
    primary=pair(campus)
    day=pair(parent,'ordinary0_')
    assert primary['writer']==day['whole']
    yield ('original','open',parent,0,day,campus/'voices.json',primary['actual'],primary['tickets'],primary)
    folders={'crosstown':'crosstown_eval','crosstownr':'crosstownr','homeroom':'homeroom',
             'breakwater':'breakwater','briar':'briar_eval','tinker':'tinker_eval'}
    for label,key in folders.items():
        location=o/f'v2{key}{i}'
        if not location.exists():continue
        for d in sorted(location.iterdir()):
            if not (d/'repeat.json').exists():continue
            p=pair(d)
            ref=p['ref']
            assert ref['seed']==i
            arm=ref['split']
            n=ref['n']
            assert re.fullmatch('[a-z]+',arm)and (d.name==arm or d.name.startswith('leased_'+arm+'_'))
            daily=pair(d,f'ordinary{n}_')
            assert daily['whole']==ref['whole']and daily['deck']==day['deck']
            if label in ('briar','tinker'):
                assert stamp(daily)==p['daily']
                doc=p['stories']['fire']
                f=d/'fire_voices.json'
            else:
                assert stamp(daily)==p['ordinary_proof']
                doc=p['fire']
                f=d/'voices.json'
            assert daily['summary']['all']==p['ordinary']
            yield label,arm,d,n,daily,f,doc['file'],doc['contents'],p


def emit(h,o):
    from briar_deck import b
    ids=b.encoder(h)
    alphabet=tr.stations(ids)
    assert len(set(alphabet))==23 and all(8<=x<4096 for x in alphabet)
    out=defaultdict(list)
    done=set()
    for i in (1,2,3):
        for group,arm,root,n,d,f,proof,tickets,p in returns(h,o,i):
            label=group,i,arm
            assert label not in done
            done.add(label)
            k=dict(study=group,seed=i,arm=arm,step=n)
            day=root/f'ordinary{n}_answers.json'
            texts=json.loads(day.read_bytes())
            voices=json.loads(f.read_bytes())
            assert sha(day)==d['file']and stamp(texts)==d['history']
            assert sha(f)==proof and stamp(voices)==tickets
            counts=score(alphabet,texts,voices)
            assert counts['positive']['attempts']+counts['quiet']['attempts']==d['summary']['all']['attempts']
            assert counts['quiet']['other']+counts['quiet']['letter']==d['summary']['all']['unwanted']
            out['receipts'].append(dict(**k,writer=d['whole'],visits=d['file'],story=proof,
                                checks=stamp(p),alphabet=stamp(alphabet),reader=sha(Path(__file__))))
            for which,row in counts.items():
                out['counts'].append(dict(**k,panel=which,**row))
            x=counts['wrong']
            print(group,i,arm,x['attempts'],x['stop'],x['letter'],x['other'],x['distinct_outside'])
    for k,rows in out.items():
        for j in range(0,len(rows),400):
            report.output(f'narrowcast_{k}_{j//400+1:03d}.csv',rows[j:j+400])


if __name__=='__main__':
    assert sys.flags.isolated and not sys.flags.optimize
    h,o=map(Path,sys.argv[1:])
    assert h.is_dir()and o.is_dir()and not any((v/'.git').exists()for r in (h,o)for v in (r,*r.parents))
    emit(h,o)
