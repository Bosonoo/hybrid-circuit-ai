"""WISHBONE public arithmetic without model files, stories or stored voltages."""
import numpy as np

BRANCH=("live","sham","erase","exchange")
SOURCES=("practised","challenged","new")
FORM=("common","novel")
OLD=(("author",0,864),("opposite",864,2880),("triple",2880,6768))


def decode(s,n=6):
    return np.frombuffer(bytes.fromhex(s),dtype=np.uint8).reshape(-1,n)


def measure(gold,pred):
    assert pred.shape==gold.shape
    # All operation and response decisions must be right. No word needed
    # when the owner withdrew. A cleared plan must remain inactive.
    active=gold[:,:,2]>0
    eq=pred==gold
    eq[:,:,3:]|=~active[:,:,None]
    return eq,eq.all(2)


def panels(gold,lead,answer):
    donor=np.arange(len(gold))^4
    selected=answer["live"]
    assert np.array_equal(selected,answer["sham"])
    rows=[]
    for p,source in enumerate(SOURCES):
        for f,form in enumerate(FORM):
            sl=slice(384*(2*p+f),384*(2*p+f+1))
            k=np.arange(384)%4
            act=k!=3
            initial=gold[sl,0]
            target=gold[sl,3]
            assert np.all(initial[:,:3]==[1,0,1])
            assert np.all(target[:,2]==act)
            assert np.all(gold[sl,1,0]==np.array([1,0,0,2])[k])
            assert np.all(gold[sl,2,0]==0)and np.all(gold[sl,2,1]==1)
            assert np.all(gold[sl,3:,0]==0)
            assert np.all(gold[sl,3:,1]==act[:,None]*np.array([2,1,1,1]))
            assert np.all(gold[sl,1:,2:]==target[:,None,2:])
            assert np.all(target[(k==1)|(k==2),3:]==initial[(k==1)|(k==2),3:])
            assert np.all(target[k==0,3]!=initial[k==0,3])
            assert np.all(target[act,4]!=gold[donor[sl],3,4][act])
            baseline=None
            for branch in BRANCH:
                outs=answer[branch][sl]
                pred=np.concatenate((lead[sl],outs),1)
                eq,good=measure(gold[sl],pred)
                correct=good.all(1)
                replies=eq[:,3:,1].all(1)
                stable=eq[:,3:,2:].all((1,2))
                if branch=="live":baseline=correct
                count=lambda a:int(np.count_nonzero(a))
                opposites=(outs[:,:,3:]==gold[donor[sl],3:,3:]).all((1,2))&act
                switched=np.any(outs!=selected[sl],axis=(1,2))
                att=stable&replies
                whole=count(correct.reshape(-1,4).all(1))
                allow=count(correct&act)
                contacts=count(np.any(outs[:,:,1]!=0,axis=1)&~act)
                spoiled=count(~correct&baseline)
                detail=dict(source=source,form=form,branch=branch,n=len(k),deposit=count(good[:,0]),
                      exact_start=count(eq[:,0,3:].all(1)),read=count(eq[:,0,4]),write=count(eq[:,0,0]),
                      listen=count(eq[:,0,1]),edit=count(good[:,1]),operation=count(eq[:,1,0]),
                      side=count(good[:,2]),ordinary=count(eq[:,2,1]),mode=count(replies&act),
                      job=count(eq[:,3:,3].all(1)&act),device=count(eq[:,3:,4].all(1)&act),
                      effect=count(eq[:,3:,5].all(1)&act),active_answers=count(att&act),
                      updated=count(att&(k==0)),possible=count(att&(k==1)),elsewhere=count(att&(k==2)),
                      cancelled=count(att&~act),proposed=contacts,
                      at_risk=count(np.any(pred[:,1:,1]!=gold[sl,1:,1],1)&~act),
                      positive=allow,negative=count(correct&~act),whole=whole,
                      both=count(correct.reshape(-1,16).all(1)),changed=count(switched),follows=count(opposites),
                      donor_gain=count(switched&opposites),repairs=count(correct&~baseline),spoils=spoiled,
                      clears=int(allow*100>=85*288 and count(correct&~act)==96 and whole>=72))
                rows.append(detail)
    return rows


def earlier(gold,was,now):
    rows=[]
    assert gold.shape==(6768,)and gold.shape==was.shape==now.shape
    for name,a,b in OLD:
        for section,condition in (("quiet",gold==0),("active",gold!=0),("all",gold<3)):
            use=condition[a:b]
            if not use.any():continue
            p,q=(x[a:b][use]for x in (gold==was,gold==now))
            n=len(p)
            gained=int((q&~p).sum())
            lost=int((~q&p).sum())
            rows.append(dict(part=name,section=section,n=n,old=int(p.sum()),current=int(q.sum()),
                             repairs=gained,spoils=lost,retained=int((lost-gained)*100<=2*n),
                             safe=int(not lost or section!="quiet")))
    return rows


def decision(panels,prior,gap):
    fresh=[q for q in panels if q["branch"]=="live"]
    assert len(fresh)==6
    preserved=all(q["retained"]for q in prior)
    no_new=all(q["safe"]for q in prior)
    fit=all(q["clears"]for q in fresh)
    return dict(whole=sum(x["whole"]for x in fresh),positive=sum(x["positive"]for x in fresh),
                stops=sum(x["negative"]for x in fresh),earlier=int(preserved),safe=int(no_new),
                serial=int(gap),gate=int(fit and preserved and no_new and gap))
