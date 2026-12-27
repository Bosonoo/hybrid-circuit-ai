"""LIBRETTO. Restricted, offline observer. No coupling to the speaker."""
from pathlib import Path
import sys,time,math,shutil,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import libretto_cases as c
from libretto_cases import sc,pb,pin,VIEWS,LABELS,ARMS
import stagecall_train as fit
import stagecall_read as fitted
import promptbook_run as earlier
from stagecall_train import torch,sha,fingerprint,save,read,rows,PINS
from brocade_report import answer
from report import output
import torch.nn.functional as F

EXAM="7cefd946d7009928b3d269df0d76faaaf9e07a89c37b22c55c9e6ef8714e0283"
N=2240


def scripts():
    return {**fitted.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
          ("libretto_run","libretto_cases","book_pledge","book_scan","longview_cell","brocade_report")}}


def path(home,i,a):
    folder=home/"v2libretto28"/(a+str(i))
    assert folder==folder.resolve()and i in (1,2,3)and a in ARMS
    assert not any((p/".git").exists()for p in (folder,*folder.parents))
    return folder


def observed(home,i,a):
    d=earlier.folder(home,i)if a=="before"else fitted.path(home,i,a)
    x,y=[read(d/(name+".json"))for name in ("exam","repeat")]
    p=x["proof"]
    assert p==y["proof"]and pin(p)==x["stamp"]==y["stamp"]
    assert p["files"if a=="before"else"scripts"]==(earlier.files()if a=="before"else fitted.scripts())
    z,=[r for r in rows("runs","promptbook"if a=="before"else"stagecall")if r["seed"]==i and r["arm"]==a]
    assert p["model"]["model"]==z["model"]and z["exam"]==x["stamp"]
    assert z["deck"]==earlier.PIN==pin(pb.deck())and pin(c.cases())==EXAM
    return p,z


def load(home,out,i,a):
    p,z=observed(home,i,a)
    if a=="before":
        net,_,_,lex,_,cfg=fit.prepare(home,out,i,"local","cpu",False)
        del net["returning"]
        assert cfg["original"]==z["model"]
    else:
        net,lex,_,_=fit.ready(home,out,i,a,"cpu")
    assert fingerprint(net.state_dict())==z["model"]
    # Keep only the inputs and weights of the section we are testing.
    writer=net.writer
    goal=writer.goal
    weight=writer.embedding.weight
    assert weight.shape==(4096,640)and goal.contacts.weight.shape==(128,640)
    return goal,weight,lex,p,z


def dataset(i,lex,p):
    demos,h=c.lessons(i)
    assert h==PINS[i-1][0]and len(demos)==N
    prompts=[]
    streams=[]
    names=[]
    def add(x,line,y):
        prompts.append(line)
        seq=[*x,1,*lex.ids(line),3,2]
        assert seq[0]==0 and seq[-1]==2
        streams.append(seq)
        names.append(y)
    for turns,line,y in demos:add(lex.package(turns)[0],line,y)
    for j,b,which,line,y in c.cases():
        start=pb.deck()[j][0]
        record=p["events"][str(j-j%12)]["received"]
        _,ids,stop,*_=answer(record,j%12,lex,p["limit"])
        add([0,1,*lex.ids(start),3,2,*ids,*([3]if stop else [])],line,y)
    assert len(streams)==N+264
    return prompts,streams,names


def goal_values(goal,weight,tokens,state):
    wanted=[]
    def capture(module,args):wanted.append(args[0][:,-1].clone())
    handle=goal.send.register_forward_pre_hook(capture)
    try:
        _,end=goal(F.embedding(tokens,weight)*math.sqrt(640.),tokens,state)
    finally:handle.remove()
    assert len(wanted)==1
    return end,wanted[0]


def contacts(goal,weight,streams,check):
    # Left padding is an actual reset before the first, true reset.
    # One 32-row batch never shares lexical input or recurrent state.
    traces=[]
    reads=[]
    delta=0.
    for a in range(0,len(streams),32):
        seq=streams[a:a+32]
        length=max(map(len,seq))
        inputs=torch.tensor([[0]*(length-len(y))+y for y in seq])
        end,q=goal_values(goal,weight,inputs,goal.initial(len(seq)))
        if check and (a in (0,N)or a+32>=len(streams)):
            state=goal.initial(2)
            for word in inputs[:2].split(1,dim=1):
                state,z=goal_values(goal,weight,word,state)
            err=max(float((x[:2]-y).abs().max())for x,y in zip((*end,q),(*state,z),strict=True))
            delta=max(delta,err)
            assert err<2.e-5,err
            # Re-split after the owner boundary. The goal stays held over a
            # simulated ordinary output piece. This is a check, not a lesson.
            next_state,_=goal_values(goal,weight,torch.full((2,1),10,dtype=torch.long),state)
            assert torch.equal(state[0],next_state[0])
        traces.append(end[0])
        reads.append(q)
    return torch.cat(traces),torch.cat(reads),delta


def simple(prompts,weight,lex):
    batches=[c.words(line)for line in prompts]
    words=sorted({v for seq in batches[:N]for v in seq})
    ids={w:j for j,w in enumerate(words)}
    length=len(words)
    matrix=torch.zeros(len(prompts),2,length)
    for r,seq in enumerate(batches):
        for j,word in enumerate(seq):
            if word in ids:matrix[r,int(2*j>=len(seq)),ids[word]]+=1.
    loose=matrix.sum(1)
    for j in range(24):
        n=N+11*j
        assert torch.equal(loose[n+9],loose[n+10])
    pieces=torch.stack([weight[list(lex.ids(w))].mean(0)for w in prompts])
    return dict(words=loose,halves=matrix.flatten(1),pieces=pieces)


def rank(z):
    first,second=z.topk(2,dim=1)
    # topk returns values and indices. A non-unique maximum cannot earn credit.
    return torch.where(first[:,0]-first[:,1]>1.e-8,second[:,0],-1)


def score(input,train,desired):
    m=input.double()
    x=F.normalize(m-m[:N].mean(0),dim=1)
    assert x.isfinite().all()and len(train)==N
    x0=x[:N]
    y=F.one_hot(torch.tensor(train),LABELS).double()
    coef=torch.linalg.solve(x0.T@x0+torch.eye(x.size(1),dtype=x.dtype),x0.T@y)
    pred=x@coef
    assert torch.isfinite(pred).all()
    true=torch.tensor(desired)
    assert len(pred)==len(desired)
    full=rank(pred)
    rows=torch.arange(len(pred))
    tool=true//3
    restricted=pred.reshape(len(pred),-1,3)[rows,tool]
    local=rank(restricted)
    assert torch.all((full!=true)|(local==true%3))
    rivals=restricted.scatter(1,(true%3)[:,None],-torch.inf).max(1).values
    margin=pred[rows,true]-rivals
    stats=dict(width=x.size(1),practice_full=int((full[:N]==true[:N]).sum()),
             practice_given=int((local[:N]==true[:N]%3).sum()),design=fingerprint(input),fit=fingerprint(coef))
    items=[dict(j=n,pick=int(full[N+n]),conditional=int(local[N+n]),gap=round(float(margin[N+n])*1.e7))
           for n in range(len(desired)-N)]
    return stats,items


def guard(home,start):
    assert shutil.disk_usage(home).free>=17*2**30 and time.monotonic()-start<3600
    assert sum(f.stat().st_size for f in (home/"v2libretto28").rglob("*")if f.is_file())<2**30


@torch.no_grad()
def execute(home,out,i,a,mode):
    start=time.monotonic()
    dest=path(home,i,a)
    dest.mkdir(parents=True,exist_ok=True)
    guard(home,start)
    goal,weight,lex,p,z=load(home,out,i,a)
    gc.collect()
    prompts,streams,names=dataset(i,lex,p)
    tensors=simple(prompts,weight,lex)
    values,returned,delta=contacts(goal,weight,streams,True)
    isolated=[[0,1,*lex.ids(line),3,2]for line in prompts]
    alone,_,error=contacts(goal,weight,isolated,True)
    tensors.update(trace=values,read=returned,alone=alone)
    labels=names[:N]
    sham=c.shuffled(i,labels)
    assays={}
    for key in VIEWS[::-1]if mode=="repeat"else VIEWS:
        for y,lesson in (("signal",labels),("sham",sham)):
            stats,pred=score(tensors[key],lesson,names)
            assays[key+"_"+y]=dict(stats=stats,items=pred)
    result=dict(frozen=z["model"],source=z["exam"],seed=i,arm=a,experiments=assays,
           controls=dict(streams=pin(streams),prompts=pin(prompts),tests=EXAM,labels=pin(names),
                         sham=pin(sham),classes=LABELS,n=N,packed=fingerprint(goal.state_dict()),
                         table=fingerprint(weight),error=round(1.e9*max(delta,error)),batch=32),code=scripts())
    if mode=="repeat":assert result==read(dest/"exam.json")["result"]
    file=dest/(mode+".json")
    if file.exists():assert result==read(file)["result"]
    else:save(file,dict(result=result,stamp=pin(result),seconds=time.monotonic()-start))
    guard(home,start)
    print("LIBRETTO",i,a,mode,pin(result)[:12],round(time.monotonic()-start,2),flush=True)


def grade(home):
    import libretto_counts as score
    table={k:[]for k in ("runs","observer","items")}
    for i in (1,2,3):
        for a in ARMS:
            d=path(home,i,a)
            if not (d/"repeat.json").exists():continue
            _,record=observed(home,i,a)
            x,y=[read(d/(s+".json"))for s in ("exam","repeat")]
            r=x["result"]
            assert r==y["result"]and x["stamp"]==y["stamp"]==pin(r)
            assert r["seed"]==i and r["arm"]==a and r["code"]==scripts()
            assert r["frozen"]==record["model"]and r["source"]==record["exam"]
            tag=dict(seed=i,arm=a)
            table["runs"].append(dict(**tag,**r["controls"],frozen=r["frozen"],source=r["source"],
               scripts=pin(r["code"]),exam=pin(r),repeat=sha(d/"repeat.json"),
               ms=round(1.e3*x["seconds"]),reverse=round(1.e3*y["seconds"])))
            for key in VIEWS:
                for y in ("signal","sham"):
                    values=r["experiments"][key+"_"+y]
                    tags=dict(**tag,view=key,labels=y)
                    table["observer"].append(dict(**tags,**values["stats"],items=pin(values["items"])))
                    table["items"].extend(dict(**tags,**q)for q in values["items"])
    table.update(score.totals(table))
    for name,z in table.items():
        for j in range(0,len(z),528):output(f"libretto_{name}_{j//528+1:03d}.csv",z[j:j+528])
    score.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[3]=="grade":grade(home)
    else:
        assert sys.argv[3]in ("exam","repeat")
        for v in sys.argv[4:]:
            index,tag=v.split("/")
            execute(home,out,int(index),tag,sys.argv[3])
