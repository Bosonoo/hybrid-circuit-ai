"""R3TURNR. Same responding teacher plus a fourth, entirely new wording deck."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from turn_world import (Turns,N,CUES,TRIALS,ASIDE,CROSS,Dialogue,TEXT,Packet,sample,
                        Cards,unique,graph,SETTINGS,BEFORE,separate,check as oldcheck)

SALT=(346397,553641)
DECKS=("plain","aside","cross","blind")
LAGS=(0,1,2,4,8,32)
BLIND={
 "show":TEXT["show"],
 "go":("here {} leads to the {}.","{} points right to that {}.",
       "from {} go on to this {}.","now go from that {} to {}."),
 "back":("here {} follows the {}.","{} comes directly after that {}.",
         "to {} go back from this {}.","now go to that {} from {}."),
 "plus":("here {} also leads to the {}.","{} also points right to that {}.",
         "from {} also go on to this {}.","now also go from that {} to {}."),
 "other":("here {} also follows the {}.","{} also comes directly after that {}.",
          "to {} also go back from this {}.","now also go to that {} from {}."),
 "ignore":("please ignore the route from {} to {}.","please do not link this {} to that {}.",
           "never mind the path to {} from {}.","skip over this {} and that {}.",
           "imagine {} points to that {}.","suppose {} comes after this {}."),
 "begin":("here consider the clue {}.","begin right now with {}.",
          "take that first clue {}.","please start with this clue {}."),
 "join":("and this time {}.","combine that with the clue {}.",
         "also consider the next clue {}.","add this other clue {}."),
 "change":("instead please follow that {}.","now switch to that {}.",
           "forget it and follow this {}.","replace the clue with that {}."),
 "single":("here follow that {}.","where is that one {}?","now find the {}.","trace from the clue {}.")}


def check():
    oldcheck()
    for old in (*BEFORE,*SETTINGS,ASIDE,CROSS):
        assert separate(BLIND,old)==(38,38)
    Dialogue("cpu",True,BLIND)


def make(seed,style,n=N):
    held=style!="practice"
    form={"practice":TEXT,"plain":TEXT,"aside":ASIDE,"cross":CROSS,"blind":BLIND}[style]
    book=Dialogue("cpu",held,form)
    r=np.random.default_rng(seed+87083)
    ix=np.arange(n)
    names=sample(r,n,16,book.n)
    cards=Cards("cpu",seed+602711,held)
    glyphs=cards.world.motifs[unique(r,len(cards.world.motifs),n)]
    # Three, four and four beats, or four beats on every path.
    lengths=np.where(r.random((n,1))<.5,4,
                     np.array([3,4,4])[r.random((n,3)).argsort(1)])
    raw,marks,access=graph(np.random.default_rng(seed+9011),book,names,lengths)
    a,b,c=r.random((n,3)).argsort(1).T
    source=names[ix,3+a]
    first=book.code(r,"begin",source)
    state=r.bit_generator.state
    join=[]
    for option in (c,b,a):
        r.bit_generator.state=state
        join.append(book.code(r,"join",names[ix,3+option]))
    assert (book.letters[join[0]]!=book.letters[join[1]]).any(-1).sum(-1).eq(1).all()
    alternate=book.code(r,"change",access[ix,a])
    absent=book.code(r,"single",names[:,15])
    noise=book.code(r,"ignore",source,names[:,15])
    direct=book.code(r,"single",access[ix,c])
    sentences=np.stack((first,*join,alternate,absent,noise,direct),1)
    markers=torch.full((n,raw.shape[1]+1),-1,dtype=torch.long)
    markers[:,:3]=torch.from_numpy(marks)
    frames,where=cards.draw(glyphs,markers)
    def packet(lines,views):
        return Packet(book.end[lines],book.letters[lines],views)
    history=packet(raw,frames[:,:-1])
    prompts=packet(sentences,frames[:,-1:].expand(-1,len(CUES),-1,-1,-1))
    dest=np.stack((a,b,c,a,b,a,a,c,c),1)
    coordinates=where[:,-1][ix[:,None],dest]
    spelling=book.spelling[names[ix[:,None],dest]]
    ink=glyphs[ix[:,None],dest]
    truth=torch.cat((coordinates[...,None],spelling,ink),-1)
    # Mechanical targets for readout scoring. No pointer expected on an
    # unresolved question or an unconnected name.
    truth[:,[0,3,6]]=-1
    return Turns(history,prompts,truth,torch.from_numpy(lengths))


if __name__=="__main__":
    check()
    print("New forms and substitutions checked.")
