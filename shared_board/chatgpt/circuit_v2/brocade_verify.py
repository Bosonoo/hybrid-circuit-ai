"""No Torch. Public BROCADE world checks, optional private vocabulary and answer check."""
from pathlib import Path
import re,sys,hashlib,json,functools
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_cases as c

STEPS=640
ALPHABET="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"
pattern=re.compile("[A-Za-z]+")
targets=re.compile("([~*+])")
WIDTH=5
SOURCES=2+WIDTH*3


class Lexicon:
    def __init__(self,home,i):
        from tokenizers import Tokenizer
        p=home/"v2books"/"edition1"/"alphabet.json"
        assert hashlib.sha256(p.read_bytes()).hexdigest()==ALPHABET
        self.t=Tokenizer.from_file(str(p))
        self.legal=json.loads((home/f"v2seafoldcourse{i}"/"queries.json").read_bytes())["legal"]

    def decode(self,pieces):
        return self.t.decode([x-8 for x in pieces if x>=8])

    @functools.lru_cache(maxsize=40000)
    def ids(self,line):
        indices=tuple(8+k for k in self.t.encode(line).ids)
        assert self.decode(indices)==line
        return indices

    def pieces(self,request):
        prompt,reply,task,roles,_=request
        ids=[]
        choices=[]
        for x in targets.split(reply):
            if not x:continue
            if x in c.ROLES:
                addr=c.ROLES.index(x)
                word=self.ids(roles[addr])
                assert 1<=len(word)<=WIDTH
                ids.extend(word)
                choices.extend(2+WIDTH*addr+j for j in range(len(word)))
            else:
                free=self.ids(x)
                ids.extend(free)
                choices.extend([0]*len(free))
        assert len(ids)==len(choices)and all(self.legal[t]for t in ids)
        assert self.decode(ids)==(c.text(reply,roles)if roles else reply)
        assert self.legal[3]
        return ids+[3],choices+[1]

    def package(self,turns):
        x=[0]
        y=[-100]
        g=[-100]
        links=[0]
        for j,req in enumerate(turns):
            prefix=[1,*self.ids(req[0]),3,2]
            ans,labels=self.pieces(req)
            x+=prefix+ans
            y+=[-100]*(len(prefix)-1)+ans+[-100]
            g+=[-100]*(len(prefix)-1)+labels+[-100]
            links+=[0]*(len(prefix)-1)+[j]*len(ans)+[0]
        assert len(x)==len(y)==len(g)==len(links)
        assert all(b<0 or a==b for a,b in zip(x[1:],y[:-1]))
        return x,y,g,links


def tests(i):
    table={p:c.exam(i,p)for p in c.PANELS}
    for k,v in table.items():
        step=8 if k=="updates"else 4
        assert len(v)==step*12
        for j,(prefix,asks,roles,follow,code)in enumerate(v):
            assert all(1<=len(pattern.findall(x))<=52 for x in (*prefix,*asks.values(),follow))
            assert all(not targets.search(x)for x in (*prefix,*asks.values(),follow))
            assert all((asks,follow)==(a[1],a[3])for a in v[j//step*step:(j//step+1)*step])
            owner,other=roles
            assert owner[0]!=other[0]and owner[1]!=other[1]and owner[2]!=other[2]
            assert all(owner[0]in pattern.findall(x)and owner[1]not in pattern.findall(x)and
                       owner[2]not in pattern.findall(x) for x in asks.values())
            assert pattern.findall(follow).count(other[0])==1
            assert owner[1]!=v[j^(step//2)][2][0][1]
            if step==4:
                assert owner[2]!=v[j^1][2][0][2]
            else:
                assert (owner[2]!=v[j^1][2][0][2])==(code[0]==code[3])
                assert (other[2]!=v[j^1][2][1][2])==(code[0]!=code[3])
            if k=="goal":
                ref=table["familiar"][j]
                assert prefix==ref[0] and roles==ref[2]and follow==ref[3]
                assert [name for name in asks if asks[name]!=ref[1][name]]==[c.TALE]
            if k in ("values","updates"):
                assert all(name not in c.PEOPLE and place not in c.SITES for _,name,place in roles)
    return table


def validate(i,home=None):
    table=tests(i)
    known={frozenset(pattern.findall(v[0][0])).intersection(set(c.PEOPLE+c.SITES+list(c.ITEMS)))
           for p,x in table.items()for v in x if p in ("familiar","wording")}
    held_ask={a for _,lookup,_,follow,_ in table["wording"]for a in (*lookup.values(),follow)}
    assert len(held_ask)>10
    lex=Lexicon(home,i)if home else None
    lesson=hashlib.sha256()
    code=hashlib.sha256()
    tasks=Counter()
    lengths=Counter()
    longest=0
    live=0
    marked=0
    chunks=0
    for j in range(1,STEPS+1):
        batch=c.train(i,j)
        assert len(batch)==8
        lesson.update(c.pin(batch).encode("ascii"))
        for sample in batch:
            assert not frozenset(pattern.findall(sample[0][0])).intersection(
                set(c.PEOPLE+c.SITES+list(c.ITEMS))) in known
            world={}
            tasks[sample[-2][2]]+=1
            for line,out,kind,roles,pairs in sample:
                words=pattern.findall(line)
                assert 1<=len(words)<=52 and not targets.search(line)
                assert line not in held_ask
                assert all(left in words and right in words for left,right in pairs)
                if roles:
                    item,person,where=roles
                    assert words.count(item)==1
                    assert world[item]==person and world[person]==where
                if kind in (c.NEWS,c.TALE):assert all(k in out for k in c.ROLES)
                if kind==c.TALE:assert len(pattern.findall(c.text(out,roles)))>=35
                world.update(pairs)
            if lex:
                packet=lex.package(sample)
                code.update(c.pin(packet).encode("ascii"))
                longest=max(longest,len(packet[0]))
                chunks+=len(packet[0])
                lengths[(len(packet[0])+31)//32*32]+=1
                live+=sum(t>=0 for t in packet[1])
                marked+=sum(t>=2 for t in packet[2])
    if lex:
        for examples in table.values():
            for history,asks,roles,follow,_ in examples:
                for sentence in (*history,*asks.values(),follow):assert lex.ids(sentence)
                for w in sum(roles,()):assert len(lex.ids(w))<=WIDTH
    print(i,"panels",c.pin(table),"course",lesson.hexdigest(),dict(tasks),flush=True)
    if lex:print("encoded",code.hexdigest(),chunks,longest,live,marked,dict(sorted(lengths.items())),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in (1,2,3):validate(i,Path(sys.argv[1])if len(sys.argv)>1 else None)
