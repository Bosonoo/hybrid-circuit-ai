"""FOUNDRY. Small imagined model town with changeable switches, original practice and test situations."""
from typing import NamedTuple


class Event(NamedTuple):
    result:str
    request:tuple
    problem:tuple
    finish:tuple
    indirect:str
    outsider:str
    check:tuple


# One item below names a switch, not the real-world cause of the effect.
OBJECTS=("lamp","drum","flute","map","whistle","card","clock","rope")
EVENTS=(
 Event("the gate opened",
       ("open the gate","get the gate open"),
       ("Two friends found the gate locked.","A family had to wait outside the gate."),
       ("The friends walked in together.","The family went inside for the concert."),
       "let the visitors through the gate","get the new guests inside the garden",
       ("gate","open","walked in","inside")),
 Event("the hall lit up",
       ("light the hall","put the lights on in the hall"),
       ("The dancers could not see in the dark hall.","A reader needed more light in the hall."),
       ("The dancers found their places.","The reader could see the page again."),
       "help people see in the hall","let the players see their music in the dark",
       ("hall","lit","found their places","see the page")),
 Event("the bell rang",
       ("ring the bell","sound the bell"),
       ("The children were waiting for the lunch bell.","The players needed the bell to start the race."),
       ("The children came in for lunch.","The players ran for the line."),
       "give a signal with the bell","send the signal for the game to begin",
       ("bell","rang","for lunch","ran for")),
 Event("the fan started",
       ("start the fan","turn the fan on"),
       ("The singers felt too hot without the fan.","The dog was hot and the fan was still."),
       ("A cool wind reached the singers.","The dog put its nose in the cool air."),
       "cool the room with the fan","give a hot puppy some cool air",
       ("fan","start","cool wind","cool air")),
 Event("the pond filled with water",
       ("fill the pond","put water in the pond"),
       ("The ducks had come back to an empty pond.","The children had boats but the pond was dry."),
       ("The ducks could swim again.","The children sailed their boats."),
       "get water into the pond","let the children float their boats on the dry pond",
       ("pond","filled","swim","sailed")),
 Event("the train stopped",
       ("stop the train","bring the train to a stop"),
       ("The train was about to miss the station.","A box had fallen on the train track."),
       ("The waiting family got on board.","A worker moved the box away in time."),
       "bring the train to rest","keep the train from going past the platform",
       ("train","stopped","got on board","moved the box")),
 Event("the lift went up",
       ("send the lift up","raise the lift"),
       ("A painter waited in the lift below the roof.","The cook needed the lift to reach the top floor."),
       ("The painter stepped onto the roof.","The cook took the soup out on the top floor."),
       "take the lift to the top","carry the waiting passengers up to the roof",
       ("lift","went up","onto the roof","soup out")),
 Event("the bridge came down",
       ("lower the bridge","bring the bridge down"),
       ("The bridge was too high for a cart to cross.","Two walkers could not cross the raised bridge."),
       ("The cart rolled across the river.","The walkers reached the far bank."),
       "put the bridge down","let a horse cross the river on the raised bridge",
       ("bridge","came down","rolled across","far bank")),
)
