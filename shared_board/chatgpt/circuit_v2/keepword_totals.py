"""Offline regrouping of anonymous action codes. No PyTorch, no weights."""
from collections import defaultdict
from itertools import product
from damper_totals import KINDS,STYLES,digits
import test_damper_public as earlier
import test_counterphrase_public as prior

ARMS=("plain","paired","retain","both")
SIZES={"order":816,"fresh":256,"new":400,"old":2880,"more":3888}


def references():
    return dict(old=earlier.read("votes"),sets=earlier.read("notices"),
                fit=earlier.read("fits"),cp=prior.read("pictures"),prob=prior.read("votes"))


def audit(t,i,r):
    def relevant(name):
        return [v for v in t[name]if v["seed"]==i]
    def ref(name):
        return [v for v in r[name]if v["seed"]==i]
    def unpack(docs,key):
        return [j for z in docs for j in digits(z[key])]
    def question(words,seq,keys):
        assert len(words)==len(seq)
        u={tuple(z[k]for k in keys):int((ans==0)==(z["y"]==0))for z,ans in zip(words,seq)}
        assert len(u)==len(words)
        return u
    def paired(u,idx):
        return int(u[(*idx,0)]and u[(*idx,1)])
    notes=relevant("coded")
    fresh=relevant("scenes")
    assert len(fresh)==256 and [x["row"]for x in fresh]==list(range(256))
    assert all(z["exact"]and not z["overlap"]for z in fresh)
    assert len({z["input"]for z in fresh})==256
    control=ref("cp")
    assert len(control)==816 and [x["row"]for x in control]==list(range(816))
    assert all(z["exact"]and not z["overlap"]for z in control)
    mix={}
    for k,a in product(KINDS,ARMS):
        tag=k+"_"+a
        key=dict(seed=i,kind=k,arm=a)
        fit,=[z for z in relevant("fits")if z["kind"]==k and z["arm"]==a]
        prev,=[z for z in ref("fit")if z["kind"]==k and z["arm"]=="notice"]
        assert prev["start"]==fit["start"]
        if a=="plain":assert prev["param"]==fit["trained"] and prev["inputs"]==fit["inputs"]
        seq={}
        for deck,n in SIZES.items():
            chunk=[v for v in notes if v["deck"]==deck]
            assert [z["offset"]for z in chunk]==list(range(0,n,128))
            assert all(len(z[tag])==1+min(128,n-z["offset"])for z in chunk)
            seq[deck]=unpack(chunk,tag)
            assert len(seq[deck])==n
        keep=1
        spoils=0
        for deck in ("old","more"):
            bank=[z for z in ref("old")if z["collection"]==deck]
            truth=unpack(bank,"truth")
            before=unpack(bank,k+"_start")
            after=seq[deck]
            assert len(truth)==len(before)==len(after)==SIZES[deck]
            if a=="plain":assert after==unpack(bank,k+"_notice")
            for y in range(3):
                subset=[j for j,gold in enumerate(truth)if y==gold]
                n=len(subset)
                ok=sum(before[j]==y for j in subset)
                got=sum(after[j]==y for j in subset)
                plus=sum(before[j]!=y==after[j]for j in subset)
                minus=sum(before[j]==y!=after[j]for j in subset)
                assert got-ok==plus-minus
                good=int(100*(ok-got)<=(2 if y else 0)*n)
                keep*=good
                spoils+=minus
                t["retention"].append(dict(**key,deck=deck,target=y,n=n,start=ok,right=got,
                        repaired=plus,spoiled=minus,keep=good))
        old=[z for z in ref("sets")if z["kind"]==k and z["arm"]=="notice"]
        if a=="plain":assert seq["new"]==[z["decision"]for z in old]
        dm=question(old,seq["new"],("group","j","n","y"))
        styles=[]
        for style in STYLES:
            pairs=[q[:-1]for q in dm if q[0]==style and q[-1]==0]
            row=dict(**key,style=style,n=len(pairs),correct=sum(paired(dm,q)for q in pairs),
                     stopped=sum(dm[q+(0,)]for q in pairs),go=sum(dm[q+(1,)]for q in pairs))
            t["transfer"].append(row)
            styles.append(row)
        assert [z["n"]for z in styles]==[8,48,48,48,48]
        total=sum(z["correct"]for z in styles[1:])
        transfer=int(styles[0]["correct"]==8 and sum(z["stopped"]for z in styles[1:])==192
                     and 100*sum(z["go"]for z in styles[1:])>=95*192
                     and 100*min(z["correct"]for z in styles[1:])>=90*48 and keep)
        if a=="plain":
            base=[z for z in ref("prob")if z["kind"]==k and z["arm"]=="notice"]
            assert [z["stop"]>.5 for z in base]==[v==0 for v in seq["order"]]
        orders=question(control,seq["order"],("lead","j","n","span","pos","y"))
        check=1
        for lead in range(3):
            hold=[]
            for pos in range(2):
                hold.append(sum(paired(orders,(lead,j,n,d,pos))for j,n,d in product(range(8),range(4),range(2))))
            changes=sum(paired(orders,(lead,j,-1,-1,2))for j in range(8))
            stop,go=(sum(right for code,right in orders.items()if code[0]==lead and code[-1]==y)for y in range(2))
            t["orders"].append(dict(**key,lead=lead,first=hold[0],last=hold[1],
                            conflicts=changes,stop=stop,go=go))
            if lead:
                check*=int(changes>=7 and stop==136 and 100*go>=95*136)
                if k=="bag":assert changes==0 and hold[0]==hold[1]
        response=question(fresh,seq["fresh"],("lead","j","n","style","y"))
        stopped,go=(sum(b for q,b in response.items()if q[-1]==y)for y in range(2))
        groups=[]
        for lead,j,n in product(range(2),range(8),range(2)):
            values=[paired(response,(lead,j,n,d))for d in range(4)]
            z=dict(**key,lead=lead,j=j,n=n,first=values[0],last=values[1],change=values[2],
                   quote=values[3],whole=int(all(values)))
            groups.append(z)
            t["groups"].append(z)
        def count(field):return sum(z[field]for z in groups)
        valid=int(fit["gap"]<=.00002 and fit["diff"]==0)
        gate=int(valid and check and transfer and stopped==128 and go>=.95*128 and count("whole")>=28)
        result=dict(**key,whole=count("whole"),first=count("first"),last=count("last"),
                    change=count("change"),quote=count("quote"),stop=stopped,go=go,
                    older=total,spoils=spoils,retained=keep,transfer=transfer,common=check,
                    valid=valid,passed=gate)
        mix[k,a]=(result,groups)
        t["decisions"].append(result)
    for k in KINDS:
        for early,late,what in (("plain","paired","course"),("retain","both","course"),
                                ("plain","retain","penalty"),("paired","both","penalty")):
            before,f=mix[k,early]
            after,g=mix[k,late]
            up=sum(b["whole"]>a["whole"]for a,b in zip(f,g))
            down=sum(b["whole"]<a["whole"]for a,b in zip(f,g))
            gain=after["whole"]-before["whole"]
            avoided=before["spoils"]-after["spoils"]
            assert up-down==gain
            hit=int(before["valid"]and after["valid"]and
                    (gain>=8 if what=="course"else avoided>0 and gain>=-1))
            t["contrasts"].append(dict(seed=i,kind=k,change=what,start=early,finish=late,
                             repaired=up,spoiled=down,gain=gain,avoided=avoided,credit=hit))
