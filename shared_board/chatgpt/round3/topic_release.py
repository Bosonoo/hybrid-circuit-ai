"""R3YR. Electrical release follows a locally selected incoming word."""
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from topic import COPY,TERM,encode,render
from topic_session import Continuity,Player,converse,weights,router,build,Scoped
from topic_revision import load


class Renew(Continuity):
    def admit(self,state,idx,raw):
        estimate=self.ear.hear(encode(raw,self.dev),state[12].index_select(0,idx))
        accept,word,pattern,after=estimate
        state[12].index_copy_(0,idx,after)
        asserted=(accept>0)&word.ne(TERM)&pattern.eq(COPY).any(-1)
        report=torch.cat((accept.gt(0).long()[:,None],word[:,None],pattern),1).tolist()
        lines=[render(a,*z[:2],z[2:]) for a,z in zip(raw,report,strict=True)]
        return lines,self.message(state,idx,encode(lines,self.dev)),asserted,word

    def release(self,state,idx,selected,asserted):
        # The voltage that permits a new word to enter also lets just its
        # selected bank return to rest. No indicator from the questioner.
        bank=state[6].view(-1,6144)
        target=8*idx+selected
        row=bank.index_select(0,target)
        bank.index_copy_(0,target,torch.where(asserted[:,None],.5,row))

    def listen(self,state,idx,raw):
        lines,code,reset,_=self.admit(state,idx,raw)
        self.release(state,idx,code,reset)
        return lines,code


def factory(tag,dev,raw=False,source=None):
    if raw:
        return build(tag,dev,True,source)
    if source is None:
        source=weights(int(tag[-1]))
    return Renew(source,dev,router(tag,dev),load(tag,dev))


@torch.inference_mode()
def selftest(dev):
    import random
    from topic_revision import example
    from long_visit import visit
    from route_eval import Lines
    rng=random.Random(93683)
    panel=[]
    for i in range(8):
        practice=[item[0] for item in example(rng)]
        texts=["My dog's name is Lucy.","Actually, my dog is called Oscar.",*practice]
        panel.append([(s,"","empty",0) for s in texts])
    for tag in ("C1","G1"):
        speaker=factory(tag,dev)
        player=Player(speaker,len(panel))
        marks=[[] for _ in panel]
        emit=speaker.release
        def record(st,idx,chosen,flag):
            before=st[6].clone()
            emit(st,idx,chosen,flag)
            expected=before.view(len(st[6]),8,-1)
            for i,j,b in zip(idx.tolist(),chosen.tolist(),flag.tolist(),strict=True):
                marks[i].append(b)
                if b:
                    expected[i,j].fill_(.5)
            assert torch.equal(st[6],before)
        speaker.release=record
        data,_=converse(player,panel,details=True)
        assert all(len(row)==len(panel[0]) for row in marks)
        assert any(b for row in marks for b in row)
        inputs=[[(s,"","empty",0) for s in row] for row in data["inputs"]]
        # Independent replay of those locally computed release decisions
        # through a plain T model and an earlier schedule.
        class Observe(Lines):
            def __call__(self,model,positions,replies,step):
                count=[len(v) for v in self.codes]
                super().__call__(model,positions,replies,step)
                for i,j in enumerate(count):
                    if len(self.codes[i])>j and marks[i][j]:
                        model.state[6].view(len(panel),8,-1)[i,self.codes[i][j]].fill_(.5)
        previous=Player(factory(tag,dev,True),len(panel))
        remember=[]
        route=Observe(inputs)
        output=visit(previous,inputs,hook=route,collect=lambda u,v:remember.extend([u,v]))
        assert data["sentences"]==remember[0] and data["limits"]==remember[1]
        assert data["beats"]==output["beats"] and data["choices"]==route.codes
        print(tag,"local bank and all characters checked")
