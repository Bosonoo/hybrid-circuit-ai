"""One lexical cascade and the existing visual pen. No access to the grading world."""
from typing import NamedTuple
import numpy as np
import torch

from keyway_cell import Pen,line,lattice,symbols,locate,colour
from keywayr_cell import Surface
from galley_cell import Galley


class Charge(NamedTuple):
    language:tuple
    pen:Pen
    opened:int
    token:int
    steps:int
    issue:int
    request:np.ndarray
    observed:np.ndarray
    tried:int
    proposal:int


def visible_page(rgb):
    # Large coloured surface indicator. A single cursor cannot occlude it.
    v=rgb[14,[728,778]]
    if (v==[129,50,149]).all(-1).any():
        return 0
    if (v==[65,75,178]).all(-1).any():
        return 1
    return -1


def launch(rgb,page):
    # Find the current drawn return / open control. Its position may change.
    region=rgb[193:]
    col=[65,75,178] if page else [129,50,149]
    f=region[:,:,0]==col[0]
    f&=region[:,:,1]==col[1]
    f&=region[:,:,2]==col[2]
    y,x=np.where(f)
    if len(y)<300 or np.ptp(x)>24 or np.ptp(y)>24:
        return None
    return np.array([.5*(x.min()+x.max()),193.+.5*(y.min()+y.max())],np.float32)


class Clerk(Galley):
    def birth(self):
        return Charge((),self.initial(),0,-1,0,0,np.empty(0,np.int16),
                      np.empty(0,np.int16),0,0)

    def new_field(self,st):
        old=st.pen
        return self.initial()._replace(memory=old.memory,place=old.place,keys=old.keys,
                                       retries=old.retries,phase=1)

    def electrical(self,st,tokens):
        # Ordinary recurrent contacts, including visual words inside a page.
        if not st.language:
            vals,state=self.net(torch.tensor([[0,*tokens]]))
        else:
            state=st.language
            for v in tokens:
                vals,state=self.net(torch.tensor([[v]]),state)
        return st._replace(language=state,token=int(vals[0,-1].argmax()))

    def prepare(self,st,page):
        k=st.token
        st=st._replace(steps=st.steps+1,tried=st.tried+int(k==6),
                       proposal=st.proposal+int(page and (k>=8 or k==6)))
        if st.steps>48:
            return st._replace(issue=41)
        if k in (4,5):
            if len(st.pen.expected) or page!=k-4:
                return st._replace(issue=42)
            return st
        if k in (3,6):
            if not len(st.pen.expected) or page!=int(k==6):
                return st._replace(issue=43)
            return st
        glyphs=self.port.output[k] if k>=8 else None
        if glyphs is None or len(st.pen.expected)+len(glyphs)>72:
            return st._replace(issue=44)
        code=np.concatenate((st.pen.expected,glyphs))
        return st._replace(pen=st.pen._replace(expected=code))

    def intake(self,rgb,st):
        raw=line(self.w,rgb,68)
        if raw is None or not len(raw):
            return st._replace(issue=45)
        pen=self.new_field(st)
        if not len(pen.place):
            xy=lattice(rgb)
            if xy is None:
                return st._replace(issue=46)
            caps=symbols(self.w,rgb,xy)
            if caps is None:
                return st._replace(issue=47)
            pen=pen._replace(place=xy,keys=caps)
        st=st._replace(opened=1,pen=pen,steps=0,request=raw,observed=np.empty(0,np.int16),
                       tried=0,proposal=0)
        return self.prepare(self.electrical(st,[1,*self.port.encode(raw),3,2]),0)

    def switch(self,st,rgb,page):
        move=st.token
        assert move in (4,5)
        if page==move-4:
            centre=launch(rgb,page)
            mouse=locate(rgb)
            if centre is None or mouse is None:
                return self.quiet(st,48)
            act,pen=self.drive(st.pen,centre,*mouse)
            return act,st._replace(pen=pen)
        if not st.pen.held:
            return self.quiet(st,49)
        codes=[move]
        if page:
            covered=(rgb[13,[76,686]]==[144,127,100]).all(-1).any()
            raw=np.empty(0,np.int16) if covered else line(self.w,rgb,15)
            if raw is None:
                return self.quiet(st,50)
            st=st._replace(observed=raw)
            codes+=[7,*self.port.encode(raw),7]
        st=self.electrical(st._replace(pen=self.new_field(st)),codes)
        nxt=self.prepare(st,page)
        return self.quiet(nxt,nxt.issue)

    @torch.inference_mode()
    def act(self,rgb,st):
        if st.issue:
            return self.quiet(st,st.issue)
        focus=colour(rgb)
        if focus<0:
            if st.opened and st.token==3 and st.pen.held and st.pen.next_key==96:
                st=self.electrical(st,[3])._replace(opened=0,token=-1,pen=self.new_field(st))
            # The transition cannot write while the editor is unavailable.
            return self.quiet(st,0)
        page=visible_page(rgb)
        if page<0:
            return self.quiet(st,51)
        if not st.opened:
            if focus or page:
                return self.quiet(st,52)
            st=self.intake(rgb,st)
        elif st.token==6 and st.pen.held and st.pen.next_key==96 and not focus:
            record=line(self.w,rgb,15)
            if not page or record is None or not np.array_equal(record,st.pen.expected):
                return self.quiet(st,53)
            st=self.prepare(self.electrical(st._replace(pen=self.new_field(st)),[6]),page)
        elif st.token>=8:
            p=st.pen
            if p.index+1==len(p.expected) and (p.clock or (p.held and 0<=p.next_key<95)):
                echo=line(self.w,rgb,143)
                if echo is not None and np.array_equal(echo,p.expected):
                    st=self.prepare(self.electrical(st,[st.token]),page)
        if st.issue:
            return self.quiet(st,st.issue)
        if st.token in (4,5):
            return self.switch(st,rgb,page)
        cmd,pen=Surface.tick(self,rgb,st.pen)
        return cmd,st._replace(pen=pen,issue=pen.reject)
