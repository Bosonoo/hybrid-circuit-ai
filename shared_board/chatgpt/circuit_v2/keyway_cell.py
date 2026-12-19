"""A recurrent RGB writer. No GUI imports, answer strings or simulator types."""
from hashlib import sha256
from typing import NamedTuple
import numpy as np
from porthole_cell import advance
from porthole_light import features
from postmark_mount import load


class Pen(NamedTuple):
    memory:np.ndarray
    expected:np.ndarray
    place:np.ndarray
    keys:np.ndarray
    marks:np.ndarray
    phase:int
    index:int
    held:int
    clock:int
    next_key:int
    reject:int
    retries:int


def normal(x):
    w=x.reshape(-1,128).astype(np.float32)
    z=np.linalg.norm(w,axis=-1,keepdims=True)
    return np.column_stack((w/np.maximum(z,1.),(z[:,0]<1.).astype(np.float32)))


def align(weights,rows):
    return (normal(255-rows)@weights).reshape(len(rows),2,95).max(1).argmax(-1).astype(np.int16)


def line(weights,rgb,y):
    r=rgb[y+17,78:667]
    caret=np.flatnonzero((r[:,0]==186)&(r[:,1]==65)&(r[:,2]==14))
    if not len(caret) or (int(caret[0])-2)%8:
        return None
    n=(int(caret[0])-2)//8
    field=rgb[y:y+16,80:80+n*8,1].reshape(16,n,8).transpose(1,0,2)
    return align(weights,field)


def lattice(rgb):
    # Find the top-left corners of visible key outlines. No pitch or order.
    all_keys=rgb[204:430]
    mask=(all_keys[:,:,0]==46)&(all_keys[:,:,1]==100)&(all_keys[:,:,2]==126)
    y,x=np.where(mask[1:,1:]&~mask[:-1,1:]&~mask[1:,:-1])
    if len(x)!=50:
        return None
    return np.stack((x+13,y+217),-1).astype(np.float32)


def symbols(weights,rgb,places):
    x,y=places.astype(np.int32).T
    green=rgb[y[:,None,None]+np.arange(-8,8)[None,:,None],x[:,None,None]+np.arange(-4,4),1]
    vals=align(weights,green)
    # Coloured function caps are recognised from a corner, never the cursor.
    edges=rgb[y-8,x-8]
    shift=(edges==[18,34,55]).all(-1)|(edges==[193,87,12]).all(-1)
    send=(edges==[10,117,86]).all(-1)
    if shift.sum()!=1 or send.sum()!=1:
        return None
    vals[shift]=95
    vals[send]=96
    return vals


def locate(rgb):
    r=rgb[::4,::4,0]
    iy,ix=np.where((r==24)|(r==187))
    if not len(iy):
        return None
    y=4*iy
    x=4*ix
    z=rgb[y,x]
    red=(z[:,0]==187)&(z[:,1]==50)&(z[:,2]==90)
    blue=(z[:,0]==24)&(z[:,1]==80)&(z[:,2]==160)
    if red.any()==blue.any():
        return None
    hit=red|blue
    x0=int(x[hit][0])
    y0=int(y[hit][0])
    marks=rgb[y0,x0]
    y1,x1=max(y0-9,0),max(x0-9,0)
    a,b=np.where((rgb[y1:y0+10,x1:x0+10]==marks).all(-1))
    if len(a)!=81:
        return None
    return np.array([x1+b.min()+4,y1+a.min()+4],np.float32),int(red.any())


def colour(rgb):
    # Two far ends of the field border, out of reach of a single occlusion.
    v=rgb[128,[64,706]]
    if ((v==[10,117,86]).all(-1)).any():
        return 1
    if ((v==[46,100,126]).all(-1)).any():
        return 0
    return -1


class Writer:
    def __init__(self,root,kind,seed,clock=False):
        motor,proof=load(root/("v2porthole"+kind+str(seed)),"go")
        assert proof["kind"]==kind and proof["seed"]==seed
        lens,info=load(root/"v2keywaylens","lines")
        self.w=lens["light"]
        self.p=motor
        self.kind=kind
        self.clock=clock
        self.proof=dict(motor=proof["weights"],sight=info["weights"],hand=proof["count"],light=self.w.size,
                        net=sha256((proof["weights"]+info["weights"]).encode()).hexdigest())

    def initial(self):
        return Pen(np.zeros(self.p["out.weight"].shape[1],np.float32),np.empty(0,np.int16),
                   np.empty((0,2),np.float32),np.empty(0,np.int16),np.empty(0,np.int16),
                   0,0,0,0,-1,0,0)

    @staticmethod
    def rest(s,why):
        return np.zeros(3,np.float32),s._replace(reject=int(why),held=0)

    def route(self,rgb,state,source=None):
        # Internal source port accepts only glyph currents from the same
        # transition in later tests. The visual copy experiment never sets it.
        expected=line(self.w,rgb,68) if source is None else source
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
            if more==st.index and st.clock<=18:
                return np.zeros(3,np.float32),st._replace(clock=st.clock+1)
            st=st._replace(clock=0,index=more,retries=st.retries+int(more==st.index))
        desired=96 if st.index==len(st.expected) else int(st.expected[st.index])
        board=st.keys if st.phase==2 else st.marks
        chosen=np.flatnonzero(board==desired)
        if not len(chosen) and st.phase==2:
            chosen=np.flatnonzero(board==95)
            desired=95
        if len(chosen)!=1:
            return self.rest(st,10)
        return self.drive(st._replace(next_key=desired),st.place[int(chosen[0])],pos,down)

    def drive(self,st,aim,pos,down):
        action,h=advance(self.p,self.kind,features(aim-pos,float(down)),st.memory)
        return action,st._replace(memory=h,held=down)
