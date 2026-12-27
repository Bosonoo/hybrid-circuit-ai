"""CARRIAGE examiner checks. No weight file or solution is passed to a learner."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carriage_read as q
from carriage_read import sources,w,c,rb,r,fit,torch


def run(src):
    # Show that swapping the hidden worker switches the grade, using the
    # four examples in one group. Count stop and grammar separately.
    viewed=c.balanced()
    assert w.stamp(viewed)==sources.PANEL
    cases=0
    for group in viewed:
        for j,entry in enumerate(group):
            assert entry["j"]==j
            for style in range(4):
                answer=dict(text=c.narrate(entry,j,style),reason="end")
                other=dict(entry,worker=entry["other"],other=entry["worker"])
                pos=r.prose(entry,answer)
                neg=r.prose(other,answer)
                limit=r.prose(entry,dict(answer,reason="limit"))
                assert pos["composed"]==neg["contrary"]==limit["event"]==1
                assert neg["event"]==pos["contrary"]==limit["composed"]==0
                # No grounding credit if the verb and actor appear with no later effect.
                stub=dict(answer,text=". ".join(answer["text"].split(". ")[:-1])+".")
                assert r.prose(entry,stub)["event"]==0
                cases+=1
    assert cases==384
    for i in (1,2,3):
        tok,mask,letters,views,labels=q.make_views(src,i)
        assert w.stamp(views)=="7ddd0f2c265059c67a183e704ba139504b209e769165e9b05d059a3f280c742a"
        assert w.stamp(labels)=="525e8355be9ccd1a5e2118e34bbc9e61e92db74566bb1c5313bc80e07da5d886"
        deck,x,y,stage=fit.material(src,i)
        # The protocol weights hold separately on every one of the 1,024 updates.
        assert deck["manifest"]==sources.COURSES[i-1]
        assert fit.k.N==c.STEPS and abs(fit.k.fade(c.STEPS)-.00003)<1.e-12
        shares=fit.costs(stage)
        assert torch.allclose(shares.sum(2),torch.ones(1024,16)/16)
        assert (shares[y==-100]==0).all()
        for j,target in enumerate((.1875,.1875,.375,.25),1):
            assert torch.allclose((shares*(stage==j)).sum((1,2)),torch.full((1024,),target))
        print(i,deck["examples"],deck["width"],deck["review"],deck["manifest"],flush=True)
        del shares,x,y,stage
    print("CARRIAGE, 384 examiner stories and four counterchecks, three signed streams")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run(Path(sys.argv[1]))
