"""TINKER. Every tool is credible for each of four problems in its family.

The mark is a word in the assigned action. Evaluation also reports the
more permissive BRIAR action and result measure. No grading input is a
model feature. All people and situations are synthetic.
"""
JOBS=(
    (("The runners are listening for the start of a race",
      "The runners rushed down the track", "rushed"),
     ("The actors need to hear their cue through a thick curtain",
      "All the actors stepped onto the stage", "stepped"),
     ("The dancing bears are waiting for a tune",
      "The bears spun round in time to the music", "spun"),
     ("The children in the boats need a signal to turn around",
      "Every boat came safely back to the jetty", "safely")),
    (("A tiny mouse has slipped behind a dark cupboard",
      "The mouse hurried into the waiting box", "hurried"),
     ("Someone must read a notice after sunset",
      "Everyone learned when the fair would open", "learned"),
     ("The stairs are too dark for the dancers to see",
      "The dancers found their way upstairs", "upstairs"),
     ("Grandpa has lost his glasses under the bed",
      "Grandpa smiled as he put his glasses on", "smiled")),
    (("A new school garden needs a sign on the wall",
      "New visitors admired the garden sign", "admired"),
     ("The twins need to leave directions at the crossroads",
      "Their friends followed the directions to the party", "followed"),
     ("The cooks need to put the menu on a blank board",
      "The whole kitchen read the menu together", "together"),
     ("The children want a map on a bare wooden panel",
      "Each child traced a path on the finished map", "traced")),
    (("A heavy chest has to get to the other end of town",
      "The chest arrived in time for the auction", "arrived"),
     ("Two sacks of corn are needed at the mill",
      "The miller began grinding the corn", "grinding"),
     ("A stack of books has to reach the library",
      "The librarian sorted the books by subject", "sorted"),
     ("A load of ripe fruit must reach the market before lunch",
      "The fruit sellers filled their stalls before noon", "filled")),
)
TOOLS=(
    (("drum","to beat a sharp rhythm", "beat"),
     ("flute","to play a high note", "play"),
     ("horn","to sound a long blast", "blast"),
     ("gong","to strike a ringing tone", "strike")),
    (("candle","to cast a warm glow", "glow"),
     ("flashlight","to aim a narrow beam", "beam"),
     ("bulb","to light the whole room", "light"),
     ("match","to make a bright flame", "flame")),
    (("brush","to paint large blue marks", "paint"),
     ("pen","to draw lines in ink", "ink"),
     ("chalk","to leave clear white lines", "white"),
     ("pencil","to sketch fine grey lines", "sketch")),
    (("cart","to pull the load along", "pull"),
     ("truck","to drive the load away", "drive"),
     ("barrow","to wheel the load along", "wheel"),
     ("van","to carry the load inside", "carry")),
)


def scene(index,good,bad):
    assert 0<=index<16 and 0<=good<4 and 0<=bad<4 and good!=bad
    family,j=divmod(index,4)
    obstacle,result,mark=JOBS[family][j]
    a,verb,_=TOOLS[family][(j+good)%4]
    b=TOOLS[family][(j+bad)%4][0]
    return obstacle,a,b,verb,result,mark
