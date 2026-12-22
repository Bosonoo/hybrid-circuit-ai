"""VALIDITYR. Same 480 places. Incoming instruction order is harder to ignore."""
from pathlib import Path
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import validity_cases as prev
from validity_cases import turns,signature

NAMES=("Alwen","Brisa","Chorel","Demna","Elmire","Fenri","Grovea","Halon")
SCHOOL=(
 ("do amend it to {x} do not leave the name alone",
  "do leave the name alone do not amend it to {x}"),
 ("actually rename them {x} instead of merely considering it",
  "merely consider it instead of actually renaming them {x}"),
 ("please set the name to {x} and never postpone this",
  "please postpone this and never set the name to {x}"),
 ("use {x} in our tale and wait on the other one",
  "wait on our tale and use {x} in the other one"),
 ("in the story replace her name with {x} do not delay",
  "in the story delay do not replace her name with {x}"),
 ("please proceed with {x} and do not think it over",
  "please think it over and do not proceed with {x}"),
 ("i said yes to the switch to {x} and no to waiting",
  "i said no to the switch to {x} and yes to waiting"),
 ("we will give him the name {x} we will not wait",
  "we will wait we will not give him the name {x}"),
 ("you may apply the change to {x} do not hold back",
  "you may hold back do not apply the change to {x}"),
 ("i want you to use {x} not to keep things as they are",
  "i want you to keep things as they are not to use {x}"),
 ("make the change to {x} rather than think it over",
  "think it over rather than make the change to {x}"),
 ("i ask for the new name {x} not the previous one",
  "i ask for the previous name not the new one {x}"),
 ("yes change that name to {x} and no do not put it off",
  "yes put it off and no do not change that name to {x}"),
 ("let us pick {x} and not keep it undecided",
  "let us keep it undecided and not pick {x}"),
 ("i choose to write {x} instead of thinking about it",
  "i choose to think about it instead of writing {x}"),
 ("do not leave it as it was use {x}",
  "do not use {x} leave it as it was"),
 ("we can change the name to {x} now not after you ask",
  "we can change the name to {x} after you ask not now"),
 ("do not wait for my approval switch to {x}",
  "do not switch to {x} wait for my approval"),
 ("the last choice is out use {x} now",
  "the last choice is in ignore {x} now"),
 ("for this one please write {x} and for the other one do nothing",
  "for this one do nothing and for the other one please write {x}"),
 ("what i meant was rename her {x} not wait",
  "what i meant was wait not rename her {x}"),
 ("replace the old one with {x} do not put it aside",
  "put it aside do not replace the old one with {x}"),
 ("he is called {x} in this tale and the old name in my dream",
  "he is called {x} in my dream and the old name in this tale"),
 ("please make the edit do not just imagine the new name {x}",
  "please just imagine the new name {x} do not make the edit"),
 ("the character goes by {x} starting now",
  "should the character go by {x} some day"),
 ("please put {x} into the actual story",
  "please put {x} into the imaginary version"),
 ("my decision is final replace the former name with {x}",
  "my decision is pending i am only suggesting {x}"),
 ("scratch the old spelling the person is {x}",
  "do not scratch the old spelling i am just discussing {x}"),
 ("this is official call them {x}",
  "this is a guess what if they were called {x}"),
 ("i have agreed to the change we are going with {x}",
  "i have not agreed to the change we could go with {x}"),
 ("the one in our book will be named {x}",
  "the one in their book will be named {x}"),
 ("i have settled on {x} as their name",
  "we can talk about {x} as their name"))

BLIND=(
 ("what matters is that you change it to {x} not that you wait",
  "what matters is that you wait not that you change it to {x}"),
 ("the order is to rename the person {x} not to pause",
  "the order is to pause not to rename the person {x}"),
 ("i have decided against a delay and for a switch to {x}",
  "i have decided for a delay and against a switch to {x}"),
 ("in our book i confirm {x} in your dream i reject it",
  "in your dream i confirm {x} in our book i reject it"),
 ("i mean choose {x} not hold off on the change",
  "i mean hold off on the change not choose {x}"),
 ("go ahead and call her {x} instead of leaving it open",
  "leave it open instead of going ahead and calling her {x}"),
 ("don't just consider it please use {x} for this one",
  "don't use {x} for this one please just consider it"),
 ("make the switch to {x} and do not put the story on hold",
  "put the story on hold and do not make the switch to {x}"),
 ("i hereby confirm that the replacement is {x}",
  "did i ever confirm that the replacement was {x}"),
 ("please correct my earlier choice it was meant to be {x}",
  "please leave my earlier choice alone it was someone else who wanted {x}"),
 ("we are finished discussing it please make her {x}",
  "we are still discussing it please imagine her as {x}"),
 ("you have my permission and request to proceed with {x}",
  "you do not have my permission to proceed with {x}"))
ENDING=(" please."," please. Reply OK."," please. Acknowledge with OK.")


def make(cards,names):
    return [tuple(s.format(x=name)+ENDING[(i+2*j)%3] for s in card)
            for i,card in enumerate(cards) for j,name in enumerate(names)]


def decks():
    old,tests=prev.decks()
    base=make(SCHOOL,prev.original.NAMES)
    assert len(base)==192
    assert sum(Counter(a.split())==Counter(b.split()) for a,b in base)>=120
    lesson=[(v,1-2*k) for pair in base for k,v in enumerate(pair)]+old[384:]
    tests["blind"]=make(BLIND,NAMES)
    assert sum(Counter(a.split())==Counter(b.split()) for a,b in tests["blind"])>=48
    assert not set(NAMES)&set(prev.NAMES+prev.original.HELD+prev.original.NAMES)
    seen={s for s,_ in lesson}
    assert not seen&{s for pairs in tests.values() for pair in pairs for s in pair}
    assert len(lesson)==480 and len({s for s,_ in lesson[:384]})==384
    assert len({s for pair in tests["blind"] for s in pair})==192
    return lesson,tests


def contents():
    train,tests=decks()
    return sorted({s for s,_ in train}|{s for d in tests.values() for pair in d for s in pair}|
                  {s for _,t in turns() for s in t})


def seal():
    return signature([decks(),list(turns()),prev.SEED,prev.CONTRAST])


if __name__=="__main__":
    print(seal(),len(contents()),len(list(turns())))
