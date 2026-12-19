"""Native cue shape can replace a spelling estimate for a copy task only."""
import numpy as np
from postmark_mount import load
from keyway_cell import Writer,normal,align,lattice,colour,locate


def line(weights,rgb,y):
    r=rgb[y+17,78:667]
    caret=np.flatnonzero((r[:,0]==186)&(r[:,1]==65)&(r[:,2]==14))
    if not len(caret) or (int(caret[0])-2)%8:
        return None
    n=(int(caret[0])-2)//8
    field=rgb[y:y+16,80:80+n*8,1].reshape(16,n,8).transpose(1,0,2)
    return normal(255-field) if weights is None else align(weights,field)


def symbols(weights,rgb,places):
    x,y=places.astype(np.int32).T
    green=rgb[y[:,None,None]+np.arange(-8,8)[None,:,None],x[:,None,None]+np.arange(-4,4),1]
    vals=normal(255-green) if weights is None else align(weights,green)
    # Coloured function caps are recognised from a corner, never the cursor.
    edges=rgb[y-8,x-8]
    shift=(edges==[18,34,55]).all(-1)|(edges==[193,87,12]).all(-1)
    send=(edges==[10,117,86]).all(-1)
    if shift.sum()!=1 or send.sum()!=1:
        return None
    if weights is None:
        # Sentinel axes for visible Shift and Send shapes, not for letters.
        vals[shift|send]=0.
        return np.column_stack((vals,shift.astype(np.float32),send.astype(np.float32)))
    vals[shift]=95
    vals[send]=96
    return vals


class Surface(Writer):
    def __init__(self,root,kind,seed,shapes,horizon):
        assert horizon in (18,48)
        if not shapes:
            super().__init__(root,kind,seed,False)
        else:
            motor,receipt=load(root/("v2porthole"+kind+str(seed)),"go")
            assert (receipt["kind"],receipt["seed"])==(kind,seed)
            self.p=motor
            self.w=None
            self.kind=kind
            self.clock=False
            self.proof=dict(motor=receipt["weights"],sight="spatial",light=0,
                            hand=receipt["count"],net=receipt["weights"])
        self.horizon=horizon

    def route(self,rgb,state):
        expected=line(self.w,rgb,68)
        places=lattice(rgb)
        if expected is None or len(expected)==0 or places is None:
            return None
        caps=symbols(self.w,rgb,places)
        if caps is None:
            return None
        return state._replace(expected=expected,place=places,keys=caps,phase=1)

    def tick(self,rgb,st):
        assert rgb.shape==(450,800,3) and rgb.dtype==np.uint8
        focus=colour(rgb)
        if st.reject or focus<0:
            return self.rest(st,st.reject or 1)
        if not st.phase:
            routed=self.route(rgb,st)
            if routed is None:
                return self.rest(st,2)
            st=routed
        cursor=locate(rgb)
        if cursor is None:
            return self.rest(st,3)
        pos,down=cursor
        if st.phase==1:
            if not focus:
                a,b=np.where((rgb[127:185,:,0]==46)&(rgb[127:185,:,1]==100))
                if len(b)<200:
                    return self.rest(st,4)
                return self.drive(st,np.array([b.mean(),a.mean()+127],np.float32),pos,down)
            st=st._replace(phase=2,held=0)
        if not focus:
            return self.rest(st,5)
        if st.held and not down:
            if st.next_key==95:
                shift=symbols(self.w,rgb,st.place)
                if shift is None:
                    return self.rest(st,6)
                st=st._replace(marks=shift,phase=3,held=0)
            elif st.next_key==96:
                return self.rest(st,7)
            else:
                st=st._replace(phase=2,held=0,clock=1)
        if st.clock:
            more=st.index
            if self.clock:
                if st.clock>=5:
                    more+=1
            else:
                echo=line(self.w,rgb,143)
                if echo is None or len(echo)>st.index+1 or len(echo)<st.index:
                    return self.rest(st,8)
                if not np.array_equal(echo,st.expected[:len(echo)]):
                    return self.rest(st,9)
                more=len(echo)
            if more==st.index and st.clock<=self.horizon:
                return np.zeros(3,np.float32),st._replace(clock=st.clock+1)
            st=st._replace(clock=0,index=more,retries=st.retries+int(more==st.index))
        board=st.keys if st.phase==2 else st.marks
        if self.w is None:
            if st.index==len(st.expected):
                chosen=np.flatnonzero(board[:,-1])
                desired=96
            else:
                chosen=np.flatnonzero(board[:,:129]@st.expected[st.index]>.9999)
                desired=0
        else:
            desired=96 if st.index==len(st.expected) else int(st.expected[st.index])
            chosen=np.flatnonzero(board==desired)
        if not len(chosen) and st.phase==2:
            chosen=np.flatnonzero(board[:,-2]) if self.w is None else np.flatnonzero(board==95)
            desired=95
        if len(chosen)!=1:
            return self.rest(st,10)
        return self.drive(st._replace(next_key=desired),st.place[int(chosen[0])],pos,down)
