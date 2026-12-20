"""Single numerical stream, practice geometry and teacher separation."""
import os
from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from notepad_train import (create,config,schedule,learn,loss,ARMS,UPDATES,LESSONS,MODELS,
                           raw_weights,SEED)
from notepad_cell import split,STEPS,VALUE,STATE_SIZE,trigger
from notepad_course import verified,assemble_model,lessons,pair,tape,join
from notepad_cases import panel,layout,SEED,MAIN
from bookplate_world import Reading
from galley_run import codes,replay,state_distance
from bookplate_run import equal,checkpoint,restore_state,fingerprint
from wholeword_course import proof

ROOT=Path(os.environ["CIRCUIT_V2_HOME"])


def trial(rows):
    # Includes a pair of differently presented files and the same cases
    # without an initial direct question, absent page and quiet negative.
    idx=(0,1,18,19,24,25,27,26,48,49,72,73,1152,1153,1155,1156)
    return {k:[v[i] for i in idx] for k,v in rows.items()}


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tests,cls.plan,cls.proof=verified()

    def test_counts(self):
        assert self.proof["changes"]==432
        assert UPDATES==1536
        for i in (1,2,3):
            assert (schedule(i).flatten().bincount()==24).all()
        for course in ARMS:
            examples=self.plan[course]
            assert len(examples)==LESSONS and all(x[-2][-1] for x in examples[:MAIN])
            assert sum(not x[-2][0] for x in examples[:MAIN])==288

    def test_equal(self):
        b=MODELS[1]
        actor,bank,base=assemble_model(ROOT,b,1)
        a,b0=create(1)
        assert config(actor.net.region,b,1,base)==config(a,b,1,base)
        # Teacher labels are arbitrary. Switching an application target or
        # the spelling for this turn cannot affect its observation.
        lesson=self.plan["own"][3]
        x,y=lesson[:2]
        alt=(y[0],1,"Otherwise",False)
        with torch.no_grad():
            s=[tape(actor,bank,[x,z],1) for z in (y,alt)]
            assert s[0][0]==s[1][0] and s[0][2]!=s[1][2]
            v,w=join(actor.net.body,a.alphabet,s)
            for p,q in zip(v,w,strict=True):
                assert torch.equal(p,q)
        data,proofs=pair(actor,bank,trial(self.plan))
        for k in ARMS:
            a0,opt=create(1)
            row=learn(a0,opt,data[k],torch.arange(16),1)
            assert all(x>0 for x in row["gradients"].values())
            assert row["observed"]==data[k].n and row["targets"]>16 and row["silent"]
            assert raw_weights(a0)!=raw_weights(a)
            z=lessons(actor,bank,trial(self.plan)[k])[0]
            torch.testing.assert_close(z.flat,data[k].flat,rtol=.0005,atol=.0005)
            assert torch.equal(z.answer,data[k].answer)

    @torch.inference_mode()
    def test_contact(self):
        for b in MODELS:
            actor,bank,base=assemble_model(ROOT,b,1)
            reg=actor.net.region
            assert sum(x.numel() for x in reg.rest(1))==STATE_SIZE
            course=[self.plan["mixed"][i] for i in (5,19,24,72,1152,1153)]
            tape0,_=lessons(actor,bank,course)
            z=tape0.take(torch.arange(len(course)))
            many=reg(*z[:3])
            for i,history in enumerate(course):
                live=()
                for j,(msg,kind,answer,is_page) in enumerate(history):
                    gate,live=actor.net.scan(codes(msg),live,is_page)
                    s=split(live)[1]
                    torch.testing.assert_close(gate,many.action[i,j].softmax(-1),atol=.0003,rtol=.0003)
                    torch.testing.assert_close(s.read[0],many.spelling[i,j],atol=.0003,rtol=.0003)
                    torch.testing.assert_close(s.speech[0],many.speak[i,j],atol=.0003,rtol=.0003)
                    if answer:
                        prev=proof(s.bank)
                        for word in [2,*actor.port.encode(codes(answer)),3]:
                            scores,live=actor.net(torch.tensor([[word]]),live)
                            assert torch.isfinite(scores).all() and proof(split(live)[1].bank)==prev

    @torch.inference_mode()
    def test_pixels(self):
        actor,bank,_=assemble_model(ROOT,MODELS[1],1)
        case=layout(SEED,2,1)
        msg=self.plan["own"][0][0][0]
        world=Reading(bank,case,msg,"unseen page")
        q=actor.ready()
        a=actor.move(world.frame(),q)
        copy=Reading(bank,dict(case,phrase="new target"),msg,"a different page")
        assert np.array_equal(copy.frame(),world.frame())
        equal(a,actor.move(copy.frame(),q))
        page=a[1].page
        with TemporaryDirectory() as temp:
            path=Path(temp)/"snapshot.pt"
            pointer=(world.x,world.y)
            checkpoint(path,(page,pointer))
            restored,cursor=restore_state(path)
            assert cursor==pointer and fingerprint(restored)==fingerprint(page)
            assert state_distance(page.language,restored.language)==0


if __name__=="__main__":
    unittest.main()
