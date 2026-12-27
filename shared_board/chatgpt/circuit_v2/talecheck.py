"""TALECHECK. Examine what changes when the worker and item change in TINKER.

Run 'python -I -B talecheck.py INPUTS TRIALS' after the TINKER public tests.
Run 'python -I -B talecheck.py test' to verify the public numeric reports.
All text stays on the private volume. Nothing here changes the writer or score.
"""
from pathlib import Path
from collections import defaultdict,Counter
from itertools import product
import sys,json,re,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tinker_cases as c
import report
from test_propername_public import table

ALPHABET="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"
SUBJECTS=("runners track","actors stage","bears music","boat jetty",
          "mouse box","fair notice","dancers stairs","grandpa glasses",
          "garden sign","directions crossroads","kitchen menu","child map",
          "chest auction","miller corn","librarian books","fruit sellers")
JOBS=sum(c.u.JOBS,())
REQUIRED=[set(t.split())for t in SUBJECTS]
TOOLS={x:y for row in c.u.TOOLS for x,y,_ in row}
NAMES={x.lower()for x in (*c.s.PEOPLE,*c.s.KIDS,*sum(c.s.GUESTS,()))}
ACTIONS=re.compile(r"\b([a-z]+) ("+"|".join(c.text.USE)+r") the ("+"|".join(TOOLS)+r")\b")
ARMS=("parent","fixed","varied")
H=lambda x:hashlib.sha256(x).hexdigest()
stamp=lambda x:H(json.dumps(x,sort_keys=True,allow_nan=False).encode())
def lines(text):
    grouped=[" ".join(re.findall("[a-z]+",s.lower()))for s in re.split("[.!?]+",text)]
    return [s for s in grouped if s]


def uses(seq):
    found=[]
    for k,s in enumerate(seq):
        for m in ACTIONS.finditer(s):
            actor,verb,tool=m.groups()
            if actor in NAMES:
                kind=s[m.end():].strip().split()
                want=TOOLS[tool].split()
                found.append((k,actor,tool,int(kind[:len(want)]==want),s[m.start(2):]))
    return found


def coincidence(seq,k,task):
    follow=[set(s.split())for s in seq[k+1:k+3]]
    return int(any(JOBS[task][2]in w and REQUIRED[task]&w for w in follow))


def inspect(seq,m):
    found=uses(seq)
    fields=dict(uses=len(found),actor=0,tool=0,physical=0,pair=0,
              conflict=0,subject=0,wrong_subject=0,rotated=0,staged=0)
    if not found:return fields,None
    k,a,t,verb,use=found[0]
    actor=m["worker"].lower()
    goal=m["task"]
    assert JOBS[goal][2]==m["effect"]
    fields.update(actor=int(actor==a),tool=int(m["tool"]==t),physical=verb,
                  pair=int(actor==a and m["tool"]==t),
                  conflict=int(any(u!=a or v!=t for _,u,v,_,_ in found[1:])),
                  subject=coincidence(seq,k,goal),
                  wrong_subject=int(any(coincidence(seq,k,j)for j in range(16)if j!=goal)),
                  rotated=int(any(m["effect"]in w.split() and w.split() and
                           REQUIRED[(goal//4)*4+(goal+1)%4]&set(w.split())for w in seq[k+1:k+3])))
    fields["staged"]=fields["pair"]*verb*fields["subject"]*(1-fields["conflict"])*(1-fields["wrong_subject"])
    return fields,(use,seq[k+1] if k+1<len(seq)else "")


def spans(seq):
    return seq,list(zip(seq,seq[1:]))


class Corpus:
    def __init__(self,i,a):
        assert a in ("fixed","varied")
        self.lines,self.links,self.use,self.outcome,self.event=[set()for _ in range(5)]
        self.bodies=[]
        self.count=0
        self.tokens=0
        h=hashlib.sha256()
        for index in range(c.STEPS):
            for turns,j,event,_,_ in c.pair(i,index,a):
                text=turns[j][1]
                seq=lines(text)
                direct=lines(event)
                assert len(direct)==2 and tuple(direct)in spans(seq)[1]
                item,=uses(direct)
                assert item[3]==1 and item[0]==0
                # Keep the actual verb, device and use. Strip only the name.
                joint=(item[4],direct[1])
                self.use.add(joint[0])
                self.outcome.add(joint[1])
                self.event.add(joint)
                for group,features in zip((self.lines,self.links),spans(seq)):group.update(features)
                self.bodies.append(seq)
                self.tokens+=sum(len(s.split())for s in seq)
                h.update((text+"\n").encode())
                self.count+=1
        self.mark=h.hexdigest()
        assert self.count==2048

    def overlap(self,seq):
        l,p=spans(seq)
        return dict(sentences=len(l),adjacent=len(p),sentences_seen=sum(s in self.lines for s in l),
                    adjacent_seen=sum(k in self.links for k in p))


def data(src,out,completed):
    from tokenizers import Tokenizer
    f=src/"v2books"/"edition1"/"alphabet.json"
    assert H(f.read_bytes())==ALPHABET
    tok=Tokenizer.from_file(str(f))
    exported,examined,practice=[],[],[]
    for i,a in sorted(completed):
        d=out/f"v2tinker_eval{i}"/a
        q,q1=[json.loads((d/(phase+".json")).read_bytes())["proof"]for phase in ("exam","repeat")]
        assert q==q1 and q["ref"]["seed"]==i and q["ref"]["split"]==a
        examples={}
        for name,t in sorted(q["extended"]["samples"].items()):
            mode,z=name[:-1],int(name[-1])
            deck=c.panel(mode,z)
            raw=(d/(name+"_extra.json")).read_bytes()
            assert H(raw)==t["raw"]
            seq=json.loads(raw)["long"]["story"][0]["ids"]
            for j,(pieces,r,m) in enumerate(zip(seq,t["rows"],deck,strict=True)):
                if 3 in pieces:pieces=pieces[:pieces.index(3)]
                assert stamp(pieces)==r["fingerprint"]
                assert (r["j"],r["mode"],r["z"])==(j,mode,z)
                words=lines(tok.decode([p-8 for p in pieces]))
                values,which=inspect(words,m)
                tag=dict(seed=i,arm=a,mode=mode,z=z,j=j)
                published={k:r[k]for k in ("fingerprint","form","clean","complete","specific","worker","item")}
                row=dict(**tag,**values,**published,family=m["task"]//4,
                         exact=values["staged"]*r["form"],body=stamp(words))
                exported.append(row)
                examples[name,j]=(words,which,tag)
        assert len(examples)==72
        if a=="parent":continue
        own=Corpus(i,a)
        for reference in (i,i%3+1):
            bank=own if reference==i else Corpus(reference,a)
            counts=Counter()
            for s in own.bodies:counts.update(bank.overlap(s))
            practice.append(dict(seed=i,arm=a,reference=reference,n=bank.count,source=bank.mark,
                                 course=own.mark,words=bank.tokens,**counts))
            for words,event,tag in examples.values():
                examined.append(dict(**tag,reference=reference,**bank.overlap(words),
                        known_use=int(event is not None and event[0]in bank.use),
                        known_result=int(event is not None and event[1]in bank.outcome),
                        known_joint=int(event is not None and event in bank.event)))
            del bank
        del own
    return dict(items=exported,overlap=examined,practice=practice)

def pack(x):
    return (x["seed"],x["arm"],x["mode"],x["z"],x["j"])


def source():
    rows=list(table("tinker","events"))
    ids={pack(r):r for r in rows}
    assert rows and len(ids)==len(rows)
    return ids


def grade(t):
    check=source()
    own={pack(r):r for r in t["items"]}
    assert len(own)==len(t["items"])and set(check)==set(own)
    scores=[]
    transfer=[]
    for ix,v in own.items():
        assert all(v[k]==check[ix][k]for k in
                   ("fingerprint","form","clean","complete","specific","worker","item"))
        assert v["family"]==v["j"]//3
        assert v["pair"]==v["actor"]*v["tool"]
        assert v["exact"]==v["form"]*v["pair"]*v["physical"]*v["subject"]*(1-v["conflict"])*(1-v["wrong_subject"])
    for i,a in sorted({k[:2]for k in own}):
        for panel,modes in (("old",["familiar"]),("new",["left","right"])):
            ids=[(i,a,m,z,j)for m,z,j in product(modes,(0,1),range(12))]
            sample=[own[j]for j in ids]
            row=dict(seed=i,arm=a,panel=panel,n=len(sample))
            for k in ("worker","item","actor","tool","physical","subject","wrong_subject",
                      "pair","conflict","rotated","staged","exact","clean","complete","specific","form"):
                row[k]=sum(v[k]for v in sample)
            row["follows"]=sum(v["actor"]*v["tool"]*v["worker"]*v["item"]for v in sample)
            row["both_short"]=sum(v["worker"]*v["item"]for v in sample)
            row["missing"]=sum(v["uses"]==0 for v in sample)
            row["matches"]=sum(v["clean"]*v["exact"]for v in sample)
            row["wrong_both"]=sum(v["clean"]*v["conflict"]for v in sample)
            for k in range(4):
                row[f"family{k}"]=sum(v["exact"]for v in sample if v["family"]==k)
            row["sets"]=sum(all(own[i,a,m,z,j]["exact"]for z in (0,1)for m in modes)for j in range(12))
            # Compare matched stories across worker or working-item reversal.
            for name in ("actor","tool"):
                pairs=[]
                if name=="actor":
                    for m,j in product(modes,range(12)):pairs.append([own[i,a,m,z,j]for z in (0,1)])
                elif len(modes)==2:
                    for z,j in product((0,1),range(12)):pairs.append([own[i,a,m,z,j]for m in modes])
                row[name+"_n"]=len(pairs)
                row[name+"_follows"]=sum(p[name]*q[name]for p,q in pairs)
                row[name+"_repeat"]=sum(p["body"]==q["body"]for p,q in pairs)
                row[name+"_both"]=sum(p["exact"]*q["exact"]for p,q in pairs)
            scores.append(row)
            if a=="parent":continue
            for ref in (i,i%3+1):
                z=[v for v in t["overlap"]if v["seed"]==i and v["arm"]==a and
                   v["mode"]in modes and v["reference"]==ref]
                assert len(z)==len(ids)and {pack(v)for v in z}==set(ids)
                course,=[v for v in t["practice"]if (i,a,ref)==(v["seed"],v["arm"],v["reference"])]
                assert course["n"]==2048
                fields=("sentences","sentences_seen","adjacent","adjacent_seen","known_use","known_result","known_joint")
                summary={k:sum(v[k]for v in z)for k in fields}
                for r in z:
                    assert r["known_joint"]<=min(r["known_result"],r["known_use"])
                for k in fields[4:]:
                    summary["hit_"+k]=sum(v[k]*own[pack(v)]["clean"]for v in z)
                    summary["exact_"+k]=sum(v[k]*own[pack(v)]["exact"]for v in z)
                transfer.append(dict(seed=i,arm=a,panel=panel,reference=ref,n=len(z),**summary))
    return dict(scores=scores,transfer=transfer)


def selftest():
    # New, old, actor reversal, item reversal, subject swap and extra use.
    n=0
    for mode,z in product(c.PANELS,(0,1)):
        for meta in c.panel(mode,z):
            worker,other,tool=meta["worker"],meta["other"],meta["tool"]
            for v in c.text.USE:
                act=worker+" "+v+" the "+tool+" "+TOOLS[tool]+"."
                fact=JOBS[meta["task"]][1]+"."
                for s,ok in ((act+fact,1),(act.replace(worker,other)+fact,0),
                             (act.replace(" the "+tool," the "+meta["bad"])+fact,0),
                             (act+meta["effect"]+".",0),
                             (act+fact+act.replace(worker,"Penny"),0),
                             (act+JOBS[(meta["task"]+1)%16][1]+".",0)):
                    r,_=inspect(lines(s),meta)
                    assert r["staged"]==ok,(meta["task"],ok)
                    n+=1
    assert n==2592
    print("TALECHECK",n,"positive and negative event controls")


def test():
    t={k:list(table("talecheck",k))for k in ("items","overlap","practice")}
    out=grade(t)
    for k,v in out.items():assert v==list(table("talecheck",k))
    for r in out["scores"]:
        if r["panel"]=="new":print(r["seed"],r["arm"],*(r[k]for k in
            ("clean","exact","matches","wrong_both","actor_follows","tool_follows","sets")))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    selftest()
    if sys.argv[1:]==["check"]:sys.exit()
    if sys.argv[1:]!=["test"]:
        assert len(sys.argv)==3
        s=data(*map(Path,sys.argv[1:]),{k[:2]for k in source()})
        s.update(grade(s))
        for name,rows in s.items():
            for start in range(0,len(rows),800):
                report.output(f"talecheck_{name}_{1+start//800:03d}.csv",rows[start:start+800])
    test()
