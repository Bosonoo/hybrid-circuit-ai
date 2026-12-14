"""Original line-drawing demonstrations for M1. Teacher and grader only.
The inference model does not import this file or receive a picture index.
"""
from itertools import product
import numpy as np

NAMES = (("house","tent","boat","castle"),("tree","flower","windmill","flag"),
         ("sun","moon","cloud","kite"))
TRIPLES = np.array(list(product(range(4),repeat=3)),dtype=np.int32)
TRAIN = TRIPLES[TRIPLES.sum(1)%4!=0]
TEST = TRIPLES[TRIPLES.sum(1)%4==0]
PROMPTS = ("Draw a {0}, a {1} and a {2}.","Please draw a {0} with a {1} and a {2}.",
           "Can you paint a {0}, a {1} and a {2}?", "Sketch the {0}, the {1} and the {2}.",
           "Please make a picture of a {0}, a {1} and a {2}.",
           "Paint a {0}, a {1} and a {2} for me.","Draw the {0} and the {1} with the {2}.",
           "Could you draw the {0}, the {1} and the {2}?",
           "I want a drawing of a {0}, a {1} and a {2}.",
           "Sketch a {0} with a {1} and a {2} please.")
COMMENTS = ("I see a {0}, a {1} and a {2}.","The {0}, the {1} and the {2} look nice.",
            "A {0}, a {1} and a {2} are over there.","Where are the {0}, the {1} and the {2}?",
            "There is a {0}, a {1} and a {2}.","Do you like the {0}, the {1} and the {2}?")
GAP, DOWN, EXTRA = 36, 80, 16
DURATION = 12*(GAP+DOWN)+EXTRA


def sentence(pattern,triple,order):
    names = [group[i] for group,i in zip(NAMES,triple)]
    return pattern.format(*(names[i] for i in order))


def arc(cx,cy,rx,ry,start=0.,end=360.):
    t = np.deg2rad(np.linspace(start,end,129))
    return np.stack([cx+rx*np.cos(t),cy+ry*np.sin(t)],1)


def curve(a,b,c,d):
    t = np.linspace(0.,1.,81)[:,None]
    return (1-t)**3*a+3*t*(1-t)**2*b+3*t*t*(1-t)*c+t**3*d


def join(*lines):
    return np.concatenate(lines,axis=0)


def star(x,y,n,inner,outer,phase=-90):
    t = np.linspace(0.,2*np.pi,2*n+1)+np.deg2rad(phase)
    r = np.where(np.arange(2*n+1)%2==0,outer,inner)
    return np.stack([x+r*np.cos(t),y+r*np.sin(t)],1)


def art():
    # All shapes are original polylines or parametric curves, in canvas coordinates.
    house = [[(14,79),(14,110),(62,110),(62,79),(68,79),(38,54),(8,79),(14,79),(62,79)],
             [(49,63),(49,53),(56,53),(56,69)],
             join([(22,110)],arc(29,94,7,8,180,360),[(36,110)]),
             [(44,86),(56,86),(56,98),(44,98),(44,86),(50,86),(50,98),(50,92),(44,92),(56,92)]]
    tent = [[(8,109),(28,63),(47,109),(8,109)],
            [(28,63),(52,68),(71,104),(47,109)],
            [(18,109),(28,80),(37,109),(28,104),(28,80)],
            [(28,63),(28,49),(45,54),(28,58)]]
    boat = [[(7,95),(70,95),(59,109),(20,109),(7,95)],
            [(36,95),(36,53),(49,57),(36,61)],
            join([(32,62),(32,91),(9,91)],curve([9,91],[18,87],[28,74],[32,62])),
            join([(40,62),(42,91),(65,91)],curve([65,91],[62,80],[55,71],[40,62]))]
    castle = [[(12,69),(12,110),(65,110),(65,69),(48,69),(48,80),(29,80),(29,69),(12,69)],
              [(12,69),(10,69),(10,57),(15,57),(15,63),(20,63),(20,57),(25,57),(25,63),
               (29,63),(29,57),(32,57),(32,69),(29,69)],
              [(48,69),(46,69),(46,57),(51,57),(51,63),(56,63),(56,57),(61,57),(61,63),
               (65,63),(65,57),(68,57),(68,69),(65,69)],
              join([(31,110)],arc(38.5,97,7.5,10,180,360),[(46,110)])]
    tree = [join(curve([86,87],[69,89],[68,68],[82,66]),curve([82,66],[81,48],[105,47],[108,61]),
                 curve([108,61],[125,60],[124,81],[113,83]),curve([113,83],[107,92],[94,83],[86,87])),
            [(92,87),(90,106),(86,110),(106,110),(101,105),(100,86)],
            [(96,93),(96,76),(88,69),(96,76),(105,68)],
            [(74,110),(79,110),(77,104),(83,108),(83,101),(86,110),(108,110),(114,104),(112,110),(120,110)]]
    theta = np.linspace(-np.pi/2,3*np.pi/2,401)
    radius = 16+4*np.cos(8*theta)
    flower = [curve([95,111],[92,98],[99,96],[97,75]),
              join(curve([94,103],[80,107],[78,96],[77,92]),curve([77,92],[87,92],[91,95],[94,103]),
                   curve([94,103],[99,94],[106,91],[115,92]),curve([115,92],[115,102],[102,105],[94,103])),
              np.stack((97+radius*np.cos(theta),71+radius*np.sin(theta)),1),arc(97,71,7,7)]
    windmill = [[(82,110),(90,76),(97,70),(104,76),(112,110),(82,110)],
                join([(92,110)],arc(97,99,5,6,180,360),[(102,110)]),
                [(97,72),(83,50),(76,57),(97,72),(112,94),(119,87),(97,72)],
                [(97,72),(111,50),(118,57),(97,72),(82,94),(75,87),(97,72)]]
    flag = [[(84,110),(84,53),(86,53),(86,110)],
            join(curve([86,56],[96,47],[109,65],[120,55]),[(120,77)],
                 curve([120,77],[108,87],[99,69],[86,78])),
            star(102,67,5,3.2,7.8),
            [(74,110),(89,110),(91,104),(95,110),(105,110)]]
    sun = [star(81,24,11,15,21),arc(81,24,12,12),arc(77,22,1.8,2.3),arc(85,22,1.8,2.3)]
    moon = [join(arc(81,24,18,18,-90,-270),curve([81,42],[67,33],[70,15],[81,6])),
            star(93,12,4,2,6),star(105,31,4,3,8),star(55,19,4,2.1,5.2)]
    cloud = [join(curve([63,30],[49,30],[50,15],[63,17]),curve([63,17],[67,1],[90,2],[93,15]),
                  curve([93,15],[110,12],[113,30],[98,30]),[(63,30)]),
             [(67,35),(63,43)],[(81,35),(77,43)],[(95,35),(91,43)]]
    kite = [[(81,4),(101,16),(82,36),(63,16),(81,4)],[(81,4),(82,36)],[(63,16),(101,16)],
            join(curve([82,36],[82,47],[63,36],[61,45]),[(54,41),(54,48),(61,45),(67,42),(67,48),(61,45)])]
    return [[house,tent,boat,castle],[tree,flower,windmill,flag],[sun,moon,cloud,kite]]


def sample(path,n):
    line = np.asarray(path,dtype=float)
    length = np.linalg.norm(np.diff(line,axis=0),axis=-1)
    d = np.r_[0.,length.cumsum()]
    t = np.linspace(0.,d[-1],n)
    return np.stack([np.interp(t,d,col) for col in line.T],axis=1)


def library(n=DOWN):
    return np.array([[[sample(p,n) for p in obj] for obj in family] for family in art()],np.float32)


def picture(triples,book):
    ordered = book[np.arange(3)[None],triples]
    return ordered.reshape(len(ordered),12,*ordered.shape[-2:])


def plan(triples):
    ref = picture(triples,library())
    full = np.pad(ref,((0,0),(0,0),(GAP,0),(0,0)),mode="edge").reshape(len(ref),-1,2)
    location = np.pad(full,((0,0),(0,EXTRA),(0,0)),mode="edge")
    down = (np.arange(DURATION)%(GAP+DOWN)>=GAP)&(np.arange(DURATION)<DURATION-EXTRA)
    signal = np.stack((np.arange(DURATION)<DURATION-EXTRA,down),1).astype(np.float32)
    return (location-64.)/48.,signal
