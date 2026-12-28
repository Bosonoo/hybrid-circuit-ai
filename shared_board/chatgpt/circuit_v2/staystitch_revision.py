"""STAYSTITCH branch examiner. No commanded answer enters the circuit."""
import sys,time,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import staystitch_cases as question
import staystitch_run as study
import twinlampr_run as guide
from staystitch_run import torch,c,F,m,guard,pin,fit,DECK,B,ARMS,digest
from twinlamp_run import tell
from twinlampr_access import passes,witness,rows,np,buckets,output
from twinlamp_counts import result
OPTIONS=("guide",*ARMS)
PREFIX="staystitch"
TEST="21ad642c91bb1155a120876809445cbd353b54eb3c92a8a37bf97a990558be98"
TAPE="8bb6bf3c572c47cd4b7f0a4109ef06fcdd49542fb0d335b934beeb32fc35d8fb"


def parts(texts):
    assert pin(texts)==TEST
    assert len(texts)==576
    supplied=[r for r in c.deck()if r[0]=="after"]
    for j,prior in enumerate(supplied):
        keep,flip,off=texts[3*j:3*j+3]
        assert (keep[0],flip[0],off[0])==question.BRANCHES
        assert all(t[2].startswith(prior[2])and t[1]==prior[1]for t in (keep,flip,off))
        assert keep[3:]==flip[3:][::-1]==prior[3:] and off[3:]==("","")
    return supplied


def both(mass,mask):
    a=mask==1
    b=mask==2
    assert a.any()and b.any()
    def joint(eps):
        return int(all(witness(mass,t,eps)is not None for t in (a,b)))
    lo=joint(0.)
    hi=joint(1.e-5)
    assert lo>=hi
    return hi,lo


@torch.no_grad()
def measure(h,root,i,arms=OPTIONS):
    start=time.monotonic()
    guard(h,start)
    lex,pool,profile=fit.surface(h,root,i)
    texts=question.deck()
    src=parts(texts)
    (tokens,role),sig=fit.pack(lex,[v[2:]for v in texts])
    assert sig==TAPE and pin(c.deck())==DECK
    (initial,initial_role),_=fit.pack(lex,[q[2:]for q in src])
    prefix=initial.repeat_interleave(3,dim=0)
    assert torch.equal(tokens[prefix>=8],prefix[prefix>=8])
    assert (tokens.ge(8).sum(1)>prefix.ge(8).sum(1)).all()
    assert len(tokens)%B==len(initial)%B==0 and len(tokens)==576
    info=[]
    for a in arms:
        parent=guide if a=="guide"else study
        model,_,final=parent.fit.load(h,i,a,profile)
        exam=parent.read(parent.packet(h,i,a,"exam"))
        replay=parent.read(parent.packet(h,i,a,"repeat"))
        assert exam["proof"]==replay["proof"]and pin(exam["proof"])==exam["stamp"]==replay["stamp"]
        assert exam["proof"]["scripts"]==parent.code()and exam["proof"]["read"]==final["mark"]["hash"]
        archived=[v for v in exam["proof"]["data"]if v["panel"]=="after"]
        assert len(archived)==192
        tests=[]
        by_index={}
        for j in range(0,len(initial),B):
            ids=initial[j:j+B]
            x=F.embedding(ids,pool)
            (_,_,g,r,_)=m.inspect(model,x,ids.ge(8),"split")
            end_mass=m.expanded(g,r)
            for k in range(B):
                q=archived[j+k]
                assert q["case"]==pin(src[j+k][2])
                assert digest(g[k])==q["write"]and digest(r[k])==q["hold"]
                mask=initial_role[j+k].numpy()
                end=int(np.flatnonzero(mask)[-1])+1
                first=m.expanded(g[k:k+1,:end],r[k:k+1,:end])[0]
                assert torch.equal(first,m.expanded(g[k^1:(k^1)+1,:end],r[k^1:(k^1)+1,:end])[0])
                before,weak=both(first.double().numpy(),mask[:end])
                after,bound=both(end_mass[k].double().numpy(),mask)
                by_index[j+k]=dict(source=q["case"],opening=result(q),before=before,weak=weak,
                             after=after,bound=bound,pre=digest(first),post=digest(end_mass[k]))
        guard(h,start)
        # Full causal streams first. Reset only between independent histories.
        for reverse in (False,True):
            out={}
            blocks=list(range(0,len(tokens),B))
            for j in (blocks[::-1]if reverse else blocks):
                ids=tokens[j:j+B]
                x=F.embedding(ids,pool)
                z,bank,g,r,d=m.inspect(model,x,ids.ge(8),"split")
                weights=m.weight(m.expanded(g,r),d)
                assert (z-(x*weights.unsqueeze(-1)).sum(1)/64).abs().max()<2.e-6
                # Confirm that stopping at the decision, then resuming anew,
                # reproduces the final state, including hold and routing.
                head=prefix[j:j+B].ge(8)
                mask=ids.ge(8)&~head
                cleared=torch.zeros_like(mask)
                _,state,ga,ra,_=model(x,head,cleared,model.initial(len(ids)),"split")
                _,(mid,memory),gb,rb,db=model(x,mask,cleared,state,"split")
                assert torch.allclose(memory,bank,rtol=0,atol=2.e-6)
                assert torch.allclose(db[:,-1],d,rtol=0,atol=2.e-6)
                assert torch.allclose(ga+gb,g,rtol=0,atol=2.e-6)
                assert torch.allclose(ra*rb,r,rtol=0,atol=2.e-6)
                for k in range(B):
                    if (j+k)%3==0 and k+2<B:
                        assert all(torch.equal(v[k],v[k+1])and torch.equal(v[k],v[k+2])for v in state)
                # Only now consult the examiner roles.
                rated=tell(weights,role[j:j+B],1)
                for k in range(B):
                    n=j+k
                    tag,group,text,_,_=texts[n]
                    out[n]=dict(seed=i,arm=a,n=n,branch=tag,group=group,case=pin(text),
                           **by_index[n//3],state=digest(z[k]),bank=digest(bank[k]),
                           fork=digest([s[k]for s in state]),**{key:value[k]for key,value in rated.items()})
                guard(h,start)
            record=[out[j]for j in range(len(tokens))]
            if reverse:assert record==tests
            else:tests=record
        assert digest(model.state_dict())==final["history"][-1]["net"]
        info.extend(tests)
        print("continued",i,a,pin(tests)[:10],round(time.monotonic()-start,1),flush=True)
    return info


def achieved(r):
    return result({**r,"panel":"cancelled"if r["branch"]=="quiet"else"after"})


def count(data):
    texts=question.deck()
    src=parts(texts)
    gates={ (v["seed"],v["arm"]):v for study in ("twinlampr",PREFIX)
            for v in rows("gate",study)if (v["arm"]=="guide")== (study=="twinlampr")}
    decision=[];per_group=[]
    for (i,a),block in buckets(data,"seed","arm").items():
        assert len(block)==576 and a in OPTIONS
        for j,v in enumerate(block):
            assert (v["case"],v["source"],v["n"])==(pin(texts[j][2]),pin(src[j//3][2]),j)
            assert (v["branch"],v["group"])==texts[j][:2]
            assert 0<=v["before"]<=v["weak"]<=1 and 0<=v["after"]<=v["bound"]<=1
            if j%3:
                assert all(v[key]==block[j-j%3][key]for key in
                      ("fork","pre","post","opening","before","after","weak","bound"))
        notes=block[::3]
        def pair(k):
            return sum(x[k]*y[k]for x,y in zip(notes[::2],notes[1::2],strict=True))
        assert all(x["pre"]==y["pre"]for x,y in zip(notes[::2],notes[1::2],strict=True))
        groups=[]
        for (j,),part in buckets(block,"group").items():
            assert len(part)==12
            wins={k:int(all(achieved(v)for v in part if v["branch"]==k))for k in question.BRANCHES}
            initial=int(all(x["opening"]for x in part))
            good=int(all(wins.values()))
            groups.append(dict(seed=i,arm=a,j=j,initial=initial,**wins,together=good,
                                   complete=initial*good))
        assert len(groups)==48
        scores={k:sum(u[k]for u in groups)for k in ("initial",*question.BRANCHES,"together","complete")}
        gate=gates[i,a]
        assert scores["initial"]==gate["after"]
        passed=int(scores["same"]>=36 and scores["switch"]>=30 and scores["quiet"]>=46
                   and scores["together"]>=24)
        deposit=int(scores["initial"]>=36 and pair("before")>=80)
        flex=int(pair("after")>=80 and gate["mechanism"])
        decision.append(dict(seed=i,arm=a,**scores,left=pair("before"),initial_upper=pair("weak"),
                   right=pair("after"),final_upper=pair("bound"),deposit=deposit,flex=flex,revision=passed,
                   all_tests=int(deposit and flex and passed and gate["advances"])))
        per_group.extend(groups)
    return dict(revisions=per_group,revision_gate=decision)


def main():
    if len(sys.argv)>1:
        fit.ready()
        home,root=map(Path,sys.argv[1:3])
        if sys.argv[3:]==["control"]:
            print(count(measure(home,root,1,("guide",)))["revision_gate"])
            return
        data=[r for i in range(1,4)for r in measure(home,root,i)]
        for key,group in dict(continuations=data,**count(data)).items():
            for j in range(0,len(group),288):
                output(f"staystitch_{key}_{j//288+1:03d}.csv",group[j:j+288])
    data=list(rows("continuations",PREFIX))
    for k,v in count(data).items():assert v==list(rows(k,PREFIX))
    for w in count(data)["revision_gate"]:print(*w.values())


if __name__=="__main__":main()
