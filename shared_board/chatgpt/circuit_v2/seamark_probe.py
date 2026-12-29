"""Use retained copies of electrical signals for examination only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pilothouse_cell as live
from pilothouse_cell import torch,F,speech
from pilothouse_run import examiner,fingerprint,pin
from seamark_cases import STAGES,SOURCES,SITES
path=speech.path


def address(signal,keys,form):
    if form=="peak":
        return F.normalize(keys[torch.arange(len(keys)),signal.argmax(1)],dim=1,eps=1.e-5)
    factor=dict(live=1.,soft=.5,sharp=2.)[form]
    return path.address(keys,signal*factor)


def hit(v):
    return int(min(v["gap"])>1.e-6)


def grade(author,scores,word):
    check=examiner(author,scores,word)
    return dict(correct=hit(check),gap=round(min(check["gap"])*1.e6),size=check["size"],
                target=check["code"],scores=fingerprint(scores))


def spell(author,vec):
    return author.net.floor.spell(vec[:,64:].reshape(6,32))


def track(items):
    assert items and set(items)<={0,1}
    return next((j+1 for j,v in enumerate(items)if not v),0)


def read(author,case,loc,query,copied,bank,name):
    """Evaluate a returned tape before using the chain or wanted outcome for any scoring."""
    sites,keys,order,natural,raw,log,reply=copied
    start=address(sites,keys,name)
    memory=live.separate(bank)[0]
    tape,evidence=speech.access(lambda x:author.finish(x).squeeze(-1),memory,start)
    hops,_=path.limits(order,tape,evidence,"learn")
    response=path.select(tape,hops)
    scores=spell(author,response)
    native=loc==query and name=="live"
    if native:
        assert torch.equal(tape,natural)and torch.equal(scores,raw)
        assert hops.item()==reply["depth"]and evidence[0].tolist()==reply["quality"]
    seq=case["words"]
    depth=case["length"]
    outcomes=[grade(author,spell(author,tape[:,k]),word)for k,word in enumerate(seq[1:])]
    winner=grade(author,scores,seq[depth])
    rival=grade(author,scores,seq[1 if depth>1 else -1])
    if native:assert log==examiner(author,scores,seq[depth])
    # Conditional termination using just an examiner-supplied type of question.
    target=2+int(depth>1)
    guide=F.one_hot(torch.tensor([target]),4)
    picked,_=path.limits(guide,tape,evidence,"learn")
    wanted=grade(author,spell(author,path.select(tape,picked)),seq[depth])
    best=int(sites.argmax(1))
    chosen=int(order.argmax(1))
    request=keys[:,case["location"]]
    match=F.cosine_similarity(request,start,dim=1)
    body=dict(arm=name,source=query,bank=loc,native=int(native),type=chosen,goal=target,
          correct_type=int(chosen==target),chosen=best,expected=case["location"],
          maxsite=round(float(sites.softmax(1).max())*1.e6),similarity=round(float(match)*1.e6),
          depth=hops.item(),needed=depth,exact=winner["correct"],opposite=rival["correct"],
          gap=winner["gap"],wanted_gap=outcomes[depth-1]["gap"],wanted=outcomes[depth-1]["correct"],
          stopped=picked.item(),guided=wanted["correct"],first=track([q["correct"]for q in outcomes]),
          chain=sum(q["correct"]<<j for j,q in enumerate(outcomes)),count=len(outcomes),
          rows=pin(outcomes),sites=fingerprint(sites),trace=fingerprint(tape),read=fingerprint(scores))
    assert body["trace"] and torch.isfinite(scores).all()
    return body


def deposits(author,case,bank,location):
    """Separate held link test with the true predecessor supplied by the examiner."""
    words=case["words"]
    signal=author.surface.lines([" ".join(words[:-1])])[1][:,:,:64]/8.
    assert signal.shape==(1,len(words)-1,64)
    memory=live.separate(bank)[0]
    observed=[]
    for k,word in enumerate(words[1:]):
        addr=F.normalize(signal[:,k],dim=1,eps=1.e-5)
        row=(addr[:,None]@memory).squeeze(1)
        observed.append(grade(author,spell(author,row),word))
    return dict(bank=location,count=len(observed),exact=observed[case["length"]-1]["correct"],
             gap=observed[case["length"]-1]["gap"],first=track([u["correct"] for u in observed]),
             chain=sum(u["correct"]<<j for j,u in enumerate(observed)),link=pin(observed),stamp=fingerprint(bank))


def explore(author,case,banks,inputs):
    assert tuple(inputs)==SOURCES and tuple(banks)==STAGES
    matched=[read(author,case,loc,q,inputs[q],banks[loc],a)
             for q in SOURCES for loc in STAGES for a in SITES]
    direct=[deposits(author,case,banks[loc],loc)for loc in STAGES]
    return dict(choices=matched,direct=direct)
