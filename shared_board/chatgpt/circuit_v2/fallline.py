"""FALLLINE. Match recorded decisions by their complete submitted prefix."""
from pathlib import Path
import hashlib,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import buckets,rows
from frontporch_cases import pin
import frontporch_cases as fp
import recoat_cases as rc


def load(home,i,origin,a):
    source=buckets(rows("runs",origin),"seed","arm")
    meta,=source[i,a]
    root=home/("v2"+origin+"28")/(a+str(i))
    assert root.resolve()==root
    small=json.loads((root/"exam.json").read_bytes())
    raw=(root/"repeat.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==meta["repeat"]
    rev=json.loads(raw)
    p=small["proof"]
    assert p==rev["proof"]and pin(p)==small["stamp"]==rev["stamp"]==meta["exam"]
    assert p["model"]==meta["model"]and p["limit"]==128
    assert (i,a)==(p["seed"],p["arm"])
    book=rc if origin=="recoat"else fp
    assert p["deck"]==pin(book.deck())
    group=[q for q in rows("items",origin)if (q["seed"],q["arm"])==(i,a)]
    assert pin(group)==meta["answers"]
    older={}
    if book is rc:
        control=[q for q in rows("older",origin)if (q["seed"],q["arm"])==(i,a)]
        assert pin(control)==meta["control"]and len(control)==48
        older={q["j"]:q for q in control}
    return p,buckets(group,"style","j"),older


def read(log,k,row=None):
    seq=log["tape"]["ids"][k]
    sent=[s for s in seq if s>=0]
    n=len(sent)
    assert n and seq==sent+[-1]*(len(seq)-n)and 3 not in sent[:-1]
    ids=sent[:-1]if sent[-1]==3 else sent
    raw,r,solo=(log[v][k][:n]for v in ("attempt","routes","solo"))
    lex=log["lexical"][k]
    assert len(raw)==len(r)==len(solo)==n and len(lex)==15 and all(0<=s<17 for s in r)
    if row:
        for name,z in zip(("piece","attempt","routing","spelling"),(ids,raw,r,lex),strict=True):
            assert pin(z)==row[name]
        assert (n!=len(ids))==row["ended"]
        assert sum(a!=b for a,b in zip(raw,sent,strict=True))==row["blocked"]
    return sent,raw,r,solo,lex


def compare(u,v):
    a,b=u[0],v[0]
    m=next((j for j,(s,t)in enumerate(zip(a,b))if s!=t),min(len(a),len(b)))
    changed=a!=b
    assert not changed or m<min(len(a),len(b))
    x,y=(g[2][m]for g in (u,v))if changed else (-1,-1)
    return dict(diff=int(changed),equal=m,oldlen=len(a),newlen=len(b),oldsrc=x,newsrc=y,
        ending=int(changed and a[m]==3),nowstop=int(changed and b[m]==3),
        rawstop=int(changed and u[1][m]==3),nowraw=int(changed and v[1][m]==3),
        same_writer=int(changed and u[3][m]==v[3][m]),
        same_proposal=int(changed and u[1][m]==v[1][m]),
        previous=int(changed and y>=2 and u[4][y-2]==b[m]),
        contact=int(changed and y>=2 and v[4][y-2]==b[m]),
        contacts=int(u[4]==v[4]),raw_head=int(u[1][0]==3),new_head=int(v[1][0]==3),
        head=u[2][0],newlead=v[2][0])


def extract(home,origin,i):
    assert origin in ("jacket","recoat")
    book=rc if origin=="recoat"else fp
    z=load(home,i,*(("frontporch","linked")if book is fp else ("recoat","w111")))
    w=load(home,i,origin,"w101")
    for sty in book.STYLES:
        for j in range(48):
            sample=book.history(j,sty)
            panel=sample["panel"]
            def extract_arm(arm):
                p,group,_=arm
                b=p["logs"][panel]
                logs=[b["opening"],*b["visits"][sty]["replies"]]
                return [(q,read(l,j%12,q))for q,l in zip(group[sty,j],logs,strict=True)]
            match=True
            for t,(name,(x,u),(y,v))in enumerate(zip(book.ORDER[panel],extract_arm(z),extract_arm(w),strict=True)):
                assert x["name"]==name==y["name"]and x["t"]==t==y["t"]
                assert x["fresh"]==j//2%2==y["fresh"]and x["message"]==y["message"]
                yield dict(deck=origin,seed=i,style=sty,j=j,t=t,name=name,fresh=x["fresh"],prior=int(match),
                  old=x["ok"],new=y["ok"],oldbad=x["blocked"],newbad=y["blocked"],noise=x["excess"],
                  louder=y["excess"],**compare(u,v))
                match=match and u[0]==v[0]


def silence(home,i):
    z,w=(load(home,i,"recoat",a)for a in ("w111","w101"))
    for j in range(48):
        def sequence(arm):
            p,_,older=arm
            b=p["records"][str(j-j%12)]["both"]
            start=[read(l,j%12)for l in b["opening"]]
            t=b["branches"]
            for k,l in ((7,t["cancel"]["log"]),(9,t["story"]["refusal"])):
                x=read(l,j%12)
                extra=int(x[0]!=[3]or x[1]!=[3])
                assert extra==((older[j]["utterance"]>>k)&1)
                yield k,x,extra,start
        for (k,u,a,x),(l,v,b,y)in zip(sequence(z),sequence(w),strict=True):
            assert k==l
            yield dict(seed=i,j=j,t=k,opening=int([r[0]for r in x]==[r[0]for r in y]),
                 before=a,after=b,**compare(u,v))


def decision(origin,i,g):
    assert len(g)==sum(len(fp.ORDER[fp.history(j,s)["panel"]])for s in fp.STYLES for j in range(48))
    for (sty,j),seq in buckets(g,"style","j").items():
        match=True
        for t,r in enumerate(seq):
            assert r["t"]==t and r["prior"]==int(match)
            assert r["diff"]or (r["equal"]==r["oldlen"]==r["newlen"]and r["oldsrc"]==r["newsrc"]==-1)
            assert not(r["ending"]and r["nowstop"])
            assert not r["ending"]or r["equal"]+1==r["oldlen"]
            match=match and not r["diff"]
    only=[r for r in g if r["fresh"]and r["name"]in ("holder","place")]
    assert len(only)==96
    gains=[r for r in only if r["new"]>r["old"]]
    same=[r for r in gains if r["prior"]]
    late=[r for r in same if r["equal"]and r["ending"]]
    def count(k):return sum(x[k]for x in late)
    return dict(deck=origin,seed=i,n=len(only),old=sum(x["old"]for x in only),new=sum(x["new"]for x in only),
      gains=len(gains),loss=sum(x["new"]<x["old"]for x in only),matched=len(same),
      prior=len(gains)-len(same),early=len(late),open=sum(x["diff"]and x["equal"]==0 for x in same),
      relay=sum(x["oldsrc"]==1 for x in late),term=count("rawstop"),
      switch=sum(x["newsrc"]>=2 for x in late),same=count("same_writer"),same15=count("contacts"),
      ready=count("previous"),contact=count("contact"),
      restricted=sum(x["newbad"]>x["oldbad"]for x in g),extra=sum(x["louder"]>x["noise"]for x in g),
      lead=int(len(same)>=(8 if origin=="jacket"else 4)and 4*len(late)>=3*len(same)))


def score(data,quiet):
    for (origin,i),g in buckets(data,"deck","seed").items():
        yield decision(origin,i,g)
    for (i,t),s in buckets(quiet,"seed","t").items():
        assert len(s)==48 and len({q["j"]for q in s})==48
        bad=[q for q in s if q["before"]<q["after"]]
        print("FALLLINE older",i,t,"lost, changed first, stop relay, matched opening",
              len(bad),sum(q["diff"]and q["equal"]==0 for q in bad),
              sum(q["head"]==1 for q in bad),sum(q["opening"]for q in bad))


def main(args):
    if args:
        from report import output
        home=Path(args[0])
        stages=list(map(int,args[1:]))
        assert stages==list(range(1,len(stages)+1))and 1<=len(stages)<=3
        data=[q for o,ids in (("jacket",[1,2,3]),("recoat",stages))for i in ids for q in extract(home,o,i)]
        quiet=[q for i in stages for q in silence(home,i)]
        decisions=list(score(data,quiet))
        for key,table in (("items",data),("quiet",quiet),("decision",decisions)):
            for k in range(0,len(table),320):
                output(f"fallline_{key}_{k//320+1:03d}.csv",table[k:k+320])
    else:
        decisions=list(score(rows("items","fallline"),rows("quiet","fallline")))
        assert decisions==list(rows("decision","fallline"))
    for r in decisions:print("FALLLINE",*r.values())


if __name__=="__main__":main(sys.argv[1:])
