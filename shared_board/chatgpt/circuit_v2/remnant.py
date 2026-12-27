"""REMNANT. Count original, directly stored text positions. No fitted model or task answer."""
from pathlib import Path
import re,hashlib,sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from tokenizers import Tokenizer
from book_glint import Glint
from refrain_cell import Refrain
from book_pledge import speakers
import longview_cell as goal
import campfire_cases as fire
import briar_cases as b
import scenecheck_cases as scene
import worldschool_balance as vocab
import report

DEPTH=(32,64,128)
FIELDS=("worker","other","tool","bad")


class Demo:
    """Zero learned content. Stamp row origins in the key and actual IDs in the value."""
    slots=Refrain.slots
    lines=Refrain.lines
    lag_width=Refrain.lag_width
    eligible=Refrain.eligible
    write=Refrain.write
    grid=torch.arange(4096).float()[:,None].expand(-1,Refrain.echo_width).clone()

    def fan(self,x):
        return x[...,1:].expand(-1,-1,Refrain.key_width)


def check_rolling(turns,seed):
    assert Refrain.slots==32 and Refrain.write is Glint.write and Refrain.eligible is Glint.eligible
    marker=Demo()
    origin=[]
    current=[]
    # A dummy continuation including ordinary text pieces tests the write latch.
    # No task answer is supplied. The source of every marker is a visible input.
    for j,words in enumerate(turns):
        if j==0:current.extend([1,8,9,3,2,13,3,0])
        current.append(1)
        for token in words:
            origin.append(len(current))
            current.append(token)
        current.extend([3,2])
        if j<len(turns)-1:current.extend([seed,seed+1,seed+2,3])
    x=torch.tensor([current])
    keys=(torch.arange(len(current)).float().view(1,-1,1)+1)/512.
    assert max(current)<4096 and len(current)<1024
    computed=[]
    for step in (len(current),11):
        owner,d=torch.zeros(1,1),torch.zeros(1,1)
        hold=(torch.zeros(1,marker.slots*marker.lines),torch.zeros(1,marker.lag_width))
        for begin in range(0,len(current),step):
            tokens=x[:,begin:begin+step]
            v=keys[:,begin:begin+step]
            panel,_,valid,hold=marker.write(tokens,v,d,hold,owner)
            d=v[:,-1]
            owner=speakers(tokens,owner)[:,-1:]
        chosen=panel[0,valid[0,-1]]
        bag=hold[0].view(32,-1)
        assert torch.equal(chosen,bag[bag.ne(0.).any(-1)])
        original=(chosen[:,0].double().atanh()*512).round().long()-1
        assert original.tolist()==origin[-32:]
        assert chosen[:,-1].tolist()==x[0,original].tolist()
        computed.append(original.tolist())
    assert computed[0]==computed[1]
    return len(computed[0])


def levels():
    # Contrast the request contact multiplier with the stored Goal voltage itself.
    torch.manual_seed(32717)
    a=goal.Goal(8,"fade",False)
    start=a.initial(1)
    _,old=a(torch.zeros(1,6,8),torch.tensor([[0,1,9,10,3,2]]),start)
    assert float(old[3][0,0])==1.
    prior=old
    t=0
    out=[]
    for ind in (1,32,128,256,512):
        n=ind-t
        _,new=a(torch.zeros(1,n,8),torch.full((1,n),11),prior)
        level=float(new[3][0,0])
        assert torch.equal(new[0],old[0])
        assert math.isclose(level,math.exp(-ind/32),rel_tol=3e-5)
        out.append(dict(emitted=ind,multiplier=level,unchanged=int(torch.equal(new[0],old[0]))))
        prior=new
        t=ind
    return out


def spans(tok,text,word):
    s=list(re.finditer(r"\b"+re.escape(word)+r"\b",text,re.I))
    assert len(s)==1,(word,len(s))
    letter=s[0]
    pos=[j for j,(a,b)in enumerate(tok.encode(text).offsets) if a<letter.end()and letter.start()<b]
    assert len(pos) and pos==list(range(pos[0],pos[-1]+1))
    return pos


def inputs(family,q):
    tale=q["story"]
    quiet=q["discuss"]
    if family=="alone":
        return {"story":tale[1:2],"quiet":quiet[1:2],"tool":quiet[1:3],
                "last":tale[1:],"after":quiet[1:]}
    assert tale[0]==quiet[0]
    return {"worker":tale[:1],"story":tale[:2],"solution":[tale[0],scene.SOLUTION],
            "quiet":quiet[:2],"tool":quiet[:3],"last":tale,"after":quiet}


def printed(tok,ids,kind,q,when,turns):
    pieces=[ids(line)for line in turns]
    positions={name:spans(tok,turns[0],q[name])for name in FIELDS}
    N=sum(map(len,pieces))
    audit=check_rolling(pieces,121+q["j"])
    assert audit==min(32,N)
    records=[]
    for k in DEPTH:
        data={}
        for name,ticks in positions.items():
            data["age_"+name]=N-min(ticks)
            data["end_"+name]=N-max(ticks)
            data[name]=int(N-min(ticks)<=k)
            data["partial_"+name]=int(N-max(ticks)<=k<N-min(ticks))
        record=dict(family=kind,j=q["j"],swap=q["swap"],when=when,slots=k,length=N,
                    initial=len(pieces[0]),initial_left=max(0,len(pieces[0])-max(0,N-k)),
                    both=data["worker"]*data["tool"],all=int(all(data[f]for f in FIELDS)),
                    verified=int(k==32),original=b.seal(pieces),**data)
        records.append(record)
    return records


@torch.no_grad()
def main(home):
    from test_remnant_public import recount
    torch.set_num_threads(1)
    assert b.audit()=="58021f785fe26284f32f9b87463fc47222f0b3b324118c977012bbca5c8408cb"
    ids=vocab.encoder(home)
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    results=[]
    for kind in ("fire","new","alone"):
        for z in (0,1):
            cards=fire.rows(z)if kind=="fire"else b.panel(z,kind=="new")
            for q in cards:
                for when,turns in inputs(kind,q).items():
                    results.extend(printed(tok,ids,kind,q,when,turns))
    levels_table=levels()
    totals=recount(results)
    for name,rows in (("places",results),("ages",levels_table),("coverage",totals)):
        report.output(f"remnant_{name}_001.csv",rows)
    for s in totals:
        if s["slots"]==32:
            print(*[s[k]for k in ("family","when","worker","tool","both","all")])
    print("Tests",len(results)//3,"bases",len(totals),"cohorts",levels_table[-2:])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main(Path(sys.argv[1]))
