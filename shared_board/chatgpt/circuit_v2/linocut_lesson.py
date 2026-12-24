"""Twelve hand-authored demonstrations. Offline fit and grading only."""
import math
import numpy as np

SUBJECTS="drum lantern horn mirror bell flute radio flag whistle trumpet gong kite".split()
STEPS=320


def arc(x,y,a,b,lo=0,hi=360):
    phase=np.linspace(math.radians(lo),math.radians(hi),max(6,round(abs(hi-lo)/4))+1)
    z=np.column_stack((x+a*np.cos(phase),y+b*np.sin(phase)))
    return [(float(u),float(v))for u,v in z]


def pictures():
    # Normalised training coordinates. Positive vertical motion goes down the page.
    return dict(
      drum=[arc(46,38,35,13),
          [(11,38),(11,72)]+arc(46,72,35,13,180,0)+[(81,38)],
          [(13,44),(24,81),(36,51),(47,84),(58,51),(69,81),(79,44)],
          [(26,34),(54,10)],[(55,37),(86,14)]],
      lantern=[[(24,34),(24,71),(15,83),(15,89),(85,89),(85,83),(76,71),(76,34),
                (84,34),(63,21),(37,21),(16,34),(76,34)],
          arc(50,21,13,13,180,360),[(25,71),(75,71)],[(34,35),(34,69)],
          [(66,35),(66,69)],[(48,69),(41,64),(42,57),(51,44),(52,55),(58,59),(58,65),(53,69)]],
      horn=[[(12,31),(23,31),(39,46),(51,50),(52,42),(68,19),(87,40),(66,59),
             (56,77),(43,84),(27,84),(16,76),(11,64),(12,55),(20,48),(31,48),
             (23,38),(12,38),(12,31)],
          [(34,57),(24,57),(22,65),(28,73),(39,74),(45,67),(44,61),(34,57)],
          [(65,22),(84,43)],[(59,30),(75,49)]],
      mirror=[arc(48,36,29,28),
          [(43,64),(40,84),(44,91),(53,91),(57,84),(53,64)],
          arc(48,36,23,22),[(32,37),(45,24)],[(38,44),(55,27)]],
      bell=[[(13,71),(13,65),(20,61),(25,53),(27,37),(30,27),(38,20),
             (50,17),(62,20),(70,27),(73,37),(75,53),(80,61),(87,65),(87,71),(13,71)],
            arc(50,17,7,8,180,360),[(17,64),(83,64)],arc(50,71,11,12,0,180),
            [(30,49),(32,35),(38,28)]],
      flute=[[(10,69),(75,9),(89,24),(24,84),(10,69)],[(19,61),(33,76)],[(66,18),(80,32)],
             *[arc(x,79-.92*(x-15),3,3) for x in (29,39,49,59,69)]],
      radio=[[(12,32),(88,32),(88,83),(12,83),(12,32)],[(20,32),(68,8)],
             arc(36,57,17,17),arc(36,57,10,10),[(61,42),(81,42),(81,49),(61,49),(61,42)],
             arc(70,65,7,7)],
      flag=[[(20,91),(20,15),(25,15),(25,91),(20,91)],
            [(25,17),(38,12),(47,12),(63,20),(73,21),(86,17),(86,57),(74,61),
             (62,60),(46,52),(38,52),(25,57),(25,17)],
            [(25,37),(38,32),(46,32),(63,40),(73,41),(86,37)],[(8,91),(37,91)]],
      whistle=[[(37,38),(84,38),(91,44),(91,56),(64,56),(56,62)]+arc(34,60,22,22,5,270),
               arc(34,60,10,10),[(45,38),(45,48),(57,48),(57,38)],
               [(21,30),(15,21)],[(35,27),(35,13)],[(49,30),(55,21)]],
      trumpet=[[(8,42),(20,42),(20,46),(53,46),(67,40),(82,22),(89,22),
               (89,72),(82,72),(67,56),(53,54),(20,54),(20,58),(8,58),(8,42)],
               [(27,54),(27,73),(33,80),(53,80),(60,73),(60,54)],
               [(82,23),(82,69)],*[[ (x,69),(x,28),(x-4,28),(x+4,28)] for x in (34,43,52)]],
      gong=[[(12,87),(12,14),(88,14),(88,87)],[(6,87),(22,87)],[(78,87),(94,87)],
            [(33,14),(33,34)],[(67,14),(67,34)],arc(50,54,27,27),arc(50,54,8,8)],
      kite=[[(48,8),(80,31),(48,68),(16,31),(48,8)],[(48,8),(48,68),(60,79),(44,91)],
            [(16,31),(80,31)],[(47,73),(67,84),(68,74),(47,84),(47,73)]]
    )


def distance(line):
    return np.hypot(*np.diff(line,axis=0).T).sum()


def sample(line,n):
    xy=np.asarray(line,dtype=np.float64)
    t=np.r_[0.,np.cumsum(np.hypot(*np.diff(xy,axis=0).T))]
    assert n>=1
    if t[-1]==0:return np.repeat(xy[:1],n,axis=0)
    clock=np.linspace(0,t[-1],n+1)
    return np.stack([np.interp(clock,t,a)for a in xy.T],1)[1:]


def demo(strokes):
    # Pair stationary edges and reserve movement time by path length.
    # No corner timestamp or pen state will be provided at inference.
    paths=[]
    origin=(50.,50.)
    for line in strokes:
        paths.append([origin,line[0]])
        paths.append(line)
        origin=line[-1]
    free=STEPS-6-10*len(strokes)
    lengths=np.array([max(5.,distance(x))for x in paths])
    exact=lengths*(free-2*len(paths))/lengths.sum()
    ticks=np.floor(exact).astype(int)+2
    short=int(free-ticks.sum())
    ticks[np.argsort(-(exact-np.floor(exact)),kind="stable")[:short]]+=1
    pos=[(50.,50.)]
    press=[]
    def hold(n,v):
        pos.extend([pos[-1]]*n)
        press.extend([v]*n)
    for k,(line,n) in enumerate(zip(paths,ticks,strict=True)):
        pos.extend(sample(line,n))
        press.extend([float(k%2)]*n)
        if k%2:
            hold(2,1.)
            hold(3,0.)
        else:
            hold(3,0.)
            hold(2,1.)
    hold(6,0.)
    assert len(pos)==STEPS+1 and len(press)==STEPS
    x=np.asarray(pos)-50.
    return np.column_stack([x[:-1],np.diff(x,axis=0),press])


def course():
    shapes=pictures()
    assert list(shapes)==SUBJECTS
    z=np.stack([demo(path)for path in shapes.values()])
    assert z.shape==(12,STEPS,5) and np.isfinite(z).all()
    return z
