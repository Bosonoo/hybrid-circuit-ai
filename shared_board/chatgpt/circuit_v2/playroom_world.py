"""PLAYROOM. Training-only ordinary uses. Each goal can be served by two tools.

Within each pair, both see purposes 0 and 1. Only the first sees purpose
2 and only the second sees 3. No held action or ending is sent to the model.
All situations and wording were written for this comparison.
"""
from collections import namedtuple
Link=namedtuple("Link","goal other problem acts end")
# Each action follows a person's name. Only a '*' or '+' or '~' inside a
# teaching answer calls the original spelling targets for person, place, tool.
SET={
("drum","flute"):(
 Link("help the rowers move together","get a crew to row in time",
      "The crew kept knocking their long wooden oars together.",
      ("beat a steady rhythm on the ~","played a steady tune on the ~"),
      "At each beat the oars dipped together and the boat sped away."),
 Link("lead the lost friends back","guide the missing children home",
      "Three friends had lost their way in the thick fog.",
      ("beat the ~ beside the door","played a tune on the ~ beside the door"),
      "The friends followed the sound until they were home."),
 Link("wake the guard","get a sleeping guard up",
      "A guard had fallen asleep beside the locked gate.",
      ("gave the ~ a loud tap",None),
      "The guard woke up and opened the gate."),
 Link("call the dog home","bring a puppy back",
      "The little dog had forgotten the way home.",
      (None,"played the dog's dinner tune on the ~"),
      "The dog heard the tune and came running home.")),
("blanket","hat"):(
 Link("keep the sun out of a baby's eyes","shade an infant from the sun",
      "The bright sun was shining right into the baby's eyes.",
      ("held the ~ up to block the light","held the wide ~ up to block the light"),
      "In the shade the baby closed both eyes and fell asleep."),
 Link("carry the apples","help move a pile of fruit",
      "A basket broke and the apples rolled all over the grass.",
      ("put the apples in the ~ and lifted the corners","turned the ~ over and filled it with apples"),
      "They carried all the apples home without dropping one."),
 Link("warm a little bird","keep a cold bird warm",
      "A small bird sat shivering under a bench.",
      ("made a soft nest for the bird in the ~",None),
      "The bird soon grew warm and began to sing."),
 Link("catch falling leaves","collect the leaves before they land",
      "A child wanted a red leaf before it touched the wet ground.",
      (None,"held the ~ upside down under the falling leaves"),
      "Two red leaves landed inside and stayed dry.")),
("camera","card"):(
 Link("show a friend the flowers","let a friend see what was in bloom",
      "A friend at home could not come to see the flowers.",
      ("took a picture of the flowers with the ~","drew the flowers on the ~"),
      "That evening the friend saw the picture and smiled."),
 Link("remember the flag","keep a record of a flag design",
      "The children needed to remember the pattern on a flag.",
      ("took a close picture of the flag with the ~","drew the flag on the ~"),
      "The children used the picture to make a second flag just like it."),
 Link("record the winning runner","show which runner was first",
      "Two runners seemed to cross the line at the same time.",
      ("took a picture of the finish with the ~",None),
      "The picture showed the runner in red just ahead."),
 Link("show how the tower looked","remember a tower before it falls",
      "The sand tower was starting to fall apart.",
      (None,"made a quick drawing of the tower on the ~"),
      "The picture showed the whole tower long after the sand was gone.")),
("rope","map"):(
 Link("show the path to the mill","guide visitors to a mill",
      "The visitors kept missing the path to the mill.",
      ("laid the long ~ along the right path","marked the right path on the ~"),
      "The visitors followed the path and reached the mill."),
 Link("show where the field ends","mark the edge of a field",
      "The players did not know where the field ended.",
      ("laid the ~ along the edge of the field","drew the edge of the field on the ~"),
      "Now everyone knew where the players had to stop."),
 Link("guide people around a hole","keep walkers clear of a pit",
      "A deep hole lay in the middle of the path.",
      ("put the ~ around the hole to mark it",None),
      "The walkers saw the danger and went around it."),
 Link("guide the party to the river","show the way to the water",
      "The party could not find the path to the river.",
      (None,"traced the path to the river on the ~"),
      "The party followed the path and reached the river.")),
("clock","whistle"):(
 Link("start a race","let runners know when to begin",
      "The runners needed a signal to start the race.",
      ("held up the ~ and told them to start at twelve","blew the ~ to start the race"),
      "At the signal the runners rushed away together."),
 Link("end the game","tell the players when to stop",
      "The game was over but the players kept going.",
      ("pointed to the ~ to show that time was up","blew the ~ to end the game"),
      "The players stopped and shook hands."),
 Link("call the children to dinner","gather the children for food",
      "The children needed a signal to come in for dinner.",
      ("set the ~ to ring at dinner time",None),
      "The children heard the ring and came to dinner."),
 Link("wake the campers","get the sleeping campers up",
      "The campers were still asleep when the sun came up.",
      (None,"blew the ~ beside the tents"),
      "The campers woke up and came out of their tents.")),
("kite","lamp"):(
 Link("help a family find a tent","show the family where their tent is",
      "One family could not tell their tent from all the others.",
      ("flew the bright ~ above their tent","hung the bright ~ above their tent"),
      "The family saw the bright spot and found their tent."),
 Link("warn boats about rocks","show the boats where the rocks are",
      "Two boats were heading straight for the rocks.",
      ("flew a bright red ~ high over the rocks","raised the bright red ~ above the rocks"),
      "The sailors saw the warning and turned away in time."),
 Link("mark the finish line","show the runners where the race ends",
      "The runners could not see the end of the race.",
      ("flew the ~ over the finish line",None),
      "The runners saw the mark and ran straight to the finish."),
 Link("show where to land","guide a pilot to the landing place",
      "The pilot needed a bright signal to find the landing place.",
      (None,"raised the ~ high above the landing place"),
      "The pilot saw the signal and landed safely.")),
}


def subjects():
    assert len(SET)==6
    spots={word:(key,bit) for key in SET for bit,word in enumerate(key)}
    assert len(spots)==12
    for key,needs in SET.items():
        assert len(needs)==4
        for a,need in enumerate(needs):
            assert need.goal!=need.other
            for bit,act in enumerate(need.acts):
                assert (act is None)==(a>=2 and a!=2+bit)
                if act:assert act.count("~")==1
    return spots


ITEMS=subjects()
