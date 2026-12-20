"""Joint moving hand, late symbol decision and screen response. Simulator only."""
from hashlib import sha256
import itertools
import numpy as np

HEIGHT,WIDTH=36,64
POWER=6.
TALK=14
BATCH=48
TEST_PAIRS=128
PRACTICE=853283
DEVELOP={"regular":856513,"long":857267,"isolated":857951,"added":858433}
FONT={
 "A":"010101111101101", "B":"110101110101110", "=":"000111000111000",
 "~":"000010101000000", "?":"111001010000010", " ":"000000000000000",
 "X":"101101010101101", "O":"111101101101111", "H":"101101111101101",
 "K":"101101110101101", "T":"111010010010010", "L":"100100100100111"}
# The centre bends left in K. Distinguish it from H at the right edge.
LETTERS="XOHKTL"
PATTERN={k:np.asarray(list(map(int,v)),np.uint8).reshape(5,3)*255 for k,v in FONT.items()}
SPOTS=((23,1),(30,1),(37,1),(12,22),(49,22))
BUTTONS=np.array([[13,24],[50,24]],np.int64)


def pool(added=False,held=False):
    letters=range(6 if added else 4)
    quads=[]
    for a,b,c in itertools.permutations(letters,3):
        if (max(a,b,c)>=4)!=added:
            continue
        # Hold out ordered assignments. Reverse the first two contacts as
        # examples of the same symbols placed in different roles.
        if (a+b+c)%2==int(held):
            quads.append((a,b,c))
    return np.array(quads,dtype=np.int64)


def assignment_rows(rng,n,practice,added):
    if not added:
        choices=pool(False,not practice)
        return choices[rng.integers(len(choices),size=n)]
    recent=pool(True,not practice)
    rows=recent[rng.integers(len(recent),size=n)]
    if practice:
        # Six of 24 training pairs use only the first four glyphs.
        prior=pool(False,False)
        rows[:n//4]=prior[rng.integers(len(prior),size=n//4)]
        rng.shuffle(rows)
    return rows


def choose(rng,n,deck,practice=False):
    assert deck in DEVELOP and n>=1
    added=deck=="added"
    abc=assignment_rows(rng,n,practice,added)
    first=rng.integers(2,size=n)
    changed=rng.integers(2,size=n)
    # Three in four ask about the affected role. The other quarter probe
    # a protected association through a change to its neighbour.
    focus=np.ones(n,bool)
    focus[rng.permutation(n)[:n//4]]=False
    role=np.where(focus,changed,1-changed)
    left=rng.integers(2,size=n)
    first_value=abc[np.arange(n),role]
    alternate=abc[:,2]
    xy=rng.integers([2,9],[62,35],size=(n,2))
    delay={"isolated":17,"long":53}.get(deck)
    duration=delay if delay else int(rng.integers(19,28))
    phase=rng.random((n,2))*2*np.pi
    speed=rng.uniform(.052,.117,size=(n,2))*rng.choice([-1.,1.],size=(n,2))
    u=np.arange(duration,dtype=float)[None,:,None]
    target=np.rint(np.array([31.,21.])+np.array([22.,10.])*np.sin(phase[:,None]+speed[:,None]*u)).astype(int)
    def twins(x):
        return np.repeat(x,2,axis=0)
    actions=np.tile([0,1],n)
    answer=np.where(twins(focus)&(actions==1),twins(alternate),twins(first_value))
    # The other role competes with its original neighbour, never just the last glyph.
    distractor=np.where(focus,alternate,abc[np.arange(n),1-role])
    pair=np.stack([first_value,distractor],-1)
    shown=np.where(left[:,None],pair,pair[:,::-1])
    side=(twins(shown)[:,1]==answer).astype(int)
    length=duration+(0 if deck=="isolated" else TALK)
    marks=np.zeros((2*n,length,5,5,3),np.uint8)
    if deck!="isolated":
        for j in range(n):
            for rev in (0,1):
                t=j*2+rev
                for start,key in ((0,first[j]),(4,1-first[j]),(8,changed[j])):
                    symbol=LETTERS[abc[j,key] if start!=8 else abc[j,2]]
                    signs="AB"[key]+("=" if start!=8 or rev else "~")+symbol
                    marks[t,start:start+3,:3]=np.stack([PATTERN[c] for c in signs])
                question="AB"[role[j]]+"? "+''.join(LETTERS[k] for k in shown[j])
                marks[t,duration:]=np.stack([PATTERN[c] for c in question])
    return dict(start=twins(xy),tracks=twins(target),marks=marks,answer=answer,side=side,apply=actions,
                abc=twins(abc),focus=twins(focus),author=twins(changed),asked=twins(role),first=twins(first))


def practice(seed,step):
    assert seed in (1,2,3) and 1<=step<=1600
    r=np.random.default_rng([PRACTICE,seed,step])
    return choose(r,BATCH//2,"regular" if step<=1200 else "added",True)


def panel(deck):
    return choose(np.random.default_rng(DEVELOP[deck]),TEST_PAIRS,deck)


def proof(world):
    h=sha256()
    for k,v in sorted(world.items()):
        h.update(k.encode())
        h.update(str(v.shape).encode())
        h.update(v.astype("<i4",copy=False).tobytes())
    return h.hexdigest()


class Scene:
    def __init__(self,data):
        self.data=data
        self.n=len(data["side"])
        self.order=np.arange(self.n)
        self.t=0
        self.length=data["marks"].shape[1]
        self.horizon=data["tracks"].shape[1]
        self.xy=data["start"].copy()
        self.down=np.zeros(self.n,bool)
        self.picked=np.zeros(self.n,bool)

    def frame(self):
        rgb=np.zeros((self.n,HEIGHT,WIDTH,3),np.uint8)
        for k,(x,y) in enumerate(SPOTS):
            rgb[:,y:y+5,x:x+3,2]=self.data["marks"][:,self.t,k]
        rgb[self.picked,:,:,2]=0
        if self.t<self.horizon:
            x,y=self.data["tracks"][:,self.t].T
            rgb[self.order,y,x,0]=255
        x,y=self.xy.T
        rgb[self.order,y,x,1]=np.where(self.down,160,255)
        return rgb

    def targets(self):
        # Labels are consumed only by the teacher and supervisor.
        if self.t<self.horizon:
            goal=self.data["tracks"][:,self.t]
        else:
            goal=BUTTONS[self.data["side"]]
        return goal

    def lesson(self):
        offset=self.targets()-self.xy
        query=(self.t>=self.horizon)&~self.picked
        step=np.clip(offset/POWER,-1.,1.)
        step[self.picked]=0
        press=query&(np.linalg.norm(offset,axis=1)<=2.5)
        return step.astype(np.float32),press.astype(np.float32),query,self.data["answer"]

    def apply(self,output):
        assert output.shape==(self.n,3) and np.isfinite(output).all()
        assert np.max(np.abs(output))<=1.000001
        dx=np.rint(POWER*output[:,:2]).astype(int)
        self.xy=np.clip(self.xy+dx,[0,0],[WIDTH-1,HEIGHT-1])
        down=output[:,2]>=np.where(self.down,.35,.65)
        edge=down&~self.down
        self.down=down
        if self.t>=self.horizon:
            self.picked|=edge
        error=np.linalg.norm(self.targets()-self.xy,axis=1)
        self.t+=1
        return error,edge


def vision(rgb):
    """Fixed retinal taps, peak intensities and locations from RGB only."""
    assert rgb.shape[1:]==(HEIGHT,WIDTH,3) and rgb.dtype==np.uint8
    n=len(rgb)
    light=[rgb[:,y:y+5,x:x+3,2].reshape(n,-1).astype(np.float32)/255. for x,y in SPOTS]
    # Exactly one green point and at most one red in this instrument.
    for c in (0,1):
        r=rgb[:,:,:,c].reshape(n,-1)
        i=r.argmax(1)
        level=r[np.arange(n),i].astype(np.float32)/255.
        x,y=(i%WIDTH)/31.5-1.,(i//WIDTH)/17.5-1.
        light.append(np.stack((level,x*(level>0),y*(level>0)),axis=-1).astype(np.float32))
    return np.concatenate(light,axis=1)


if __name__=="__main__":
    print({name:proof(panel(name)) for name in DEVELOP})
