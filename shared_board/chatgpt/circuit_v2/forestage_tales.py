"""FORESTAGE. Additional ordinary physical lessons for the aligned 52M course.

Written for this experiment. No sampled answers, previous evaluation outputs,
or external corpus. Each row is an aim, problem, action and observed effect.
A tilde is replaced by the tool when the teacher text is tokenised.
"""
from typing import NamedTuple


class Incident(NamedTuple):
    goal:str
    problem:str
    act:str
    effect:str


def group(lines):
    events=tuple(Incident(*r.split("|"))for r in lines.strip().splitlines())
    assert len(events)==len({r.goal for r in events})==14
    for q in events:
        assert q.act.count("~")==1 and not q.act.endswith(".")
        assert q.problem.endswith(".")and q.effect.endswith(".")
        assert not any(x in q.goal+q.act+q.effect+q.problem for x in "@%+*")
    return events


MORE={
"drum":group("""
keep the dancers together|The back row of young dancers could not see the leader.|played the dance beat on the ~|The back row turned with the front row.
find the echo|The children wondered which wall in the yard would answer them.|hit the ~ once and listened|A sharp echo came back from the stone wall.
move the sand|Some fine grains of sand lay on a tight skin.|tapped the rim of the ~|With each tap the sand jumped into little piles.
save the sheets of music|A gust was about to scatter the band music across the yard.|set the heavy ~ on the loose stack|The wind passed and every sheet stayed in place.
announce the street parade|The families indoors had no idea the parade had arrived.|marched past the windows beating the ~|Doors opened and people came out to watch.
keep the crows away|Hungry black birds were eating the newly planted corn.|made a crash on the ~|The flock rose and left the plants alone.
send a secret signal|Two teams on the grass needed a code the crowd would not understand.|beat their special pattern on the ~|Only the other team knew where to look.
hide a birthday present|The birthday child was coming into the room early.|turned the open ~ over the little blue box|The box stayed out of sight until the party.
make thunder|A school play needed the sound of a summer storm.|rolled both sticks across the ~|The audience heard thunder just before the rain scene.
slow down the march|The little marchers were almost running into one another.|played a slower beat on the ~|Soon everyone took short peaceful steps together.
help someone feel a vibration|A deaf visitor wanted to feel the music of the band.|let the visitor touch the ~ while playing|A pulse ran through the visitor's fingers.
give each team a turn|Both sides of the room kept singing at once.|used the ~ to signal each change|First one side sang and then the other.
test a tiny bridge|The builders wanted to see if a tiny wooden bridge would shake.|set it on the ~ and tapped gently|The loose middle piece began to shake.
mark the laps|The swimmer forgot how many lengths were left.|struck the ~ once for each length left|After the last single beat the swimmer finished.
"""),
"flute":group("""
teach a robin call|The young scout could not copy the call of a robin in the garden.|played the two notes on the ~|The scout sang them back in the right order.
match the choir|The choir singers all started on different notes.|gave them one clear note on the ~|The next song began in tune.
soothe a tired baby|A tired baby was crying through the long wait for the train.|played a soft song on the ~|The baby's eyes closed and the crying stopped.
lead the snake dance|The line of dancers had to wind through narrow arches.|walked ahead playing the ~|The dancers followed the tune under every arch.
warn the lookout|A lookout behind the tents near the lake could not see the fog approaching.|played the agreed warning on the ~|The lookout closed the gate before the fog arrived.
teach the scale|A pupil kept missing the note between two others.|slowly played three notes on the ~|The pupil heard the missing middle note and sang it.
find a loose key|A lovely old instrument made a little buzzing sound every evening.|tested each key on the ~ alone|The third key rattled under a finger.
show how holes change sound|One boy in the class wondered why a pipe had so many holes.|covered more holes while blowing the ~|Each new note sounded lower.
call the players back|The actors were scattered outside the village hall after lunch.|played their opening song on the ~|The actors hurried back to the stage.
copy the sound of a train|The children needed a train sound for their puppet show.|blew two high notes on the ~|The audience heard a little steam train coming into the station.
keep a line straight|The art club at school could not find a ruler.|laid the straight ~ along the paper as a guide|A pencil followed its edge in a straight line.
find a friend by the river|A friend on the other bank could answer only by song.|played the first half of their tune on the ~|A quiet reply came from behind the willows.
remember a visitor's song|A visitor sang a song nobody wanted to forget.|repeated each line on the ~|By evening the whole group could play the song.
give two puppets different voices|Two little puppet mice needed different voices without words.|played high and low notes on the ~|The children could tell the two puppets apart.
"""),
"blanket":group("""
keep the bread rolls warm|The fresh rolls had to travel a long way.|wrapped the basket in the ~|Steam still rose from the rolls at lunch.
catch the falling plums|Ripe fruit was falling on the hard stone path.|spread the soft ~ under the tree|The plums landed without a single bruise.
hide a change on stage|The actors needed time to move their paper trees.|hung the ~ across the front of the stage|Nobody saw the change until the curtain fell.
make a dark room|The afternoon light washed out the small puppet shadows.|covered the window with the thick ~|The shadows appeared sharp and dark again.
protect a glass mirror|A mirror kept rattling against the side of a wooden box.|folded the ~ around the glass|The mirror rode home without a scratch.
seat the visitors outside|The grass was too rough and dry for a picnic.|laid the ~ on a level patch|The visitors sat down to share the food.
carry the soft toys|A family had too many little soft toys for one trip.|tied the corners of the ~ around them|The toys went upstairs in one bundle.
soften the noise|The long empty room made every word echo.|hung the heavy ~ against the bare wall|The next words were easier to hear.
build the dolls a tent|Two children wanted a house for their new dolls.|draped the ~ across two chairs|The dolls had a roof and two soft walls.
signal from the beach|The sailing class needed to know where to return after the race.|waved the bright ~ on the shore|The sailors saw the colour and came back.
soften a toy plane landing|A toy plane kept breaking its nose on the floor.|folded the ~ under the end of the wooden ramp|The plane slid onto the soft pile and stopped.
keep the snow clean|A cart of white snow had to pass a dusty country lane.|covered the load with the ~|The dust landed on the cloth instead.
move a box of books|A large box of books was hard to slide across the floor.|slipped the ~ underneath and pulled its edge|The box slid gently into the other room.
separate two playful kittens|Two kittens kept trying to play during their afternoon nap.|hung the ~ between the two baskets|Out of sight of each other they fell asleep.
"""),
"hat":group("""
choose a winner fairly|Everyone wanted a fair way to pick a lucky name.|mixed the folded names inside the ~|A child slowly drew one name without looking.
hold all the loose buttons|A dozen tiny silver buttons had rolled off a table.|put the buttons in the upturned ~|They stayed together until the sewing began.
cool a tired friend|A friend was very warm after the long walk up the hill.|waved the wide ~ back and forth|A little breeze cooled the tired face.
protect a pencil drawing|Drops of rain began to fall on a pencil sketch of the garden.|held the ~ over the paper|The sketch stayed dry under the wide brim.
hide a coin for a trick|The audience was watching a bright little gold coin.|lowered the ~ over it and slid it away|When the cover came off the coin was gone.
help people find the captain|The new team had never met its new captain.|gave the captain the tall red ~ to wear|Everyone soon gathered around the right person.
draw a round sun|A child wanted to draw a round sun on the wall.|traced the circular brim of the ~|The sun was perfectly round.
help a butterfly escape|A butterfly was beating against a closed window.|gently caught it in the ~ and went outside|The small butterfly flew into the flowers.
keep a braid neat|A gust of wind threatened a carefully made braid of long hair.|tucked the braid under the ~|The braid stayed neat all the way home.
see fish in the water|The sun made the water in the pond too bright to see the fish.|shaded the viewing glass with the ~|Three silver fish came into view.
save a seat|A friend had gone to fetch a cold drink.|left the ~ on the empty chair|The friend returned to the same seat.
collect the used tickets|A box for the used train tickets had gone missing.|passed the ~ along the row|Everyone dropped a ticket inside.
make a nest|A toy bird needed a place for its wooden eggs.|turned the soft ~ upside down|The eggs settled into the hollow.
show the wind|Nobody could tell which way the gentle breeze was blowing.|held up the ~ with its long loose ribbons|The ribbons streamed toward the east.
"""),
"camera":group("""
remember the order on the shelves|The village shop had to move everything out to paint.|took a picture of each shelf with the ~|The pictures helped put every jar back in place.
see a shy fox|The little red fox never appeared when people were watching.|left the ~ to take pictures by itself|A picture taken at dawn showed the fox.
study a dance jump|A dancer wanted to see where both feet went during a turn.|recorded the jump in slow motion with the ~|The dancer saw one foot turn too soon.
read a distant sign|A notice across the wide pond was hard to read.|used the long lens on the ~ to get a close view|The words on the notice were clear.
show a plant growing|Nobody had seen the bean plant in the window growing taller.|used the ~ at the same time each day|In the pictures the stem rose past the ruler.
count the birds|The flock of birds kept moving too fast to count.|took a wide picture with the ~|The class counted twelve birds in the still picture.
spot a missing roof tile|A builder thought one small red tile was gone.|held the ~ high to photograph the roof|An empty square stood out in the picture.
record a cook's recipe|The old village cook measured everything by hand.|filmed the cook at work with the ~|The pupils could pause and copy each step.
save a rainbow reflection|A bright rainbow lay across the surface of a deep puddle.|held the ~ low and took a picture|The rainbow remained in the picture after the water dried.
light a group picture|The faces in a family picture by the window were too dark.|turned on the flash of the ~|The next picture showed every smile.
check a costume from behind|An actor could not see the back of the long coat.|took a picture from behind with the ~|The actor saw a loose button and fixed it.
record a match score|The board had to be wiped before the next match that morning.|used the ~ to photograph the numbers|The first result could still be checked later.
join a group picture|Everyone wanted to appear in the picture together for once.|set the timer on the ~ and joined the group|The picture included every person.
compare two rug colours|Two woven rugs were too far apart to see together.|used the ~ to make a picture of each rug|Side by side the pictures showed different shades of red.
"""),
"card":group("""
help a reader keep place|A new reader kept losing the line in a new book.|held the ~ just under the words|The reader followed one line at a time.
make a toy bridge|A toy car had to cross a narrow gap.|laid the stiff ~ across it|The little car rolled right over the gap.
label the peas|A child wanted to know which seeds were planted where in the garden.|wrote a label on the ~ and put it by the pot|Everyone could tell where the peas would grow.
sort the beads|Two colours of beads kept rolling into one pile.|stood the ~ between the two little piles|Each colour stayed on its own side.
fix a shaky table|One short table leg made the cups rattle.|folded the ~ and slid it under the short leg|The table stood still and the cups were safe.
send a friendly greeting|A friend in a far away town was feeling lonely.|wrote a warm message on the ~ and posted it|The friend read the message and smiled.
mark a page|It was time to stop reading a long book about animals.|slipped the ~ between the open pages|The book opened at the right page later.
make a rabbit shadow|A puppet show needed a little black rabbit.|cut a rabbit shape from the ~ and held it in the light|The rabbit appeared on the white screen.
make wind for a toy boat|A little paper boat needed wind for its sail.|waved the ~ behind the sail|The boat sailed across the bowl.
collect the crumbs|Tiny crumbs were stuck in a shallow crack in the table.|swept them out with the edge of the ~|The crack was clean again.
explain equal parts|A pupil could not picture four equal parts of a cake.|folded the ~ in half twice and opened it|Four equal spaces appeared between the folds.
choose the next stop|The walking club needed to vote in secret.|gave each walker a piece of the ~ to mark|The votes showed a clear winner.
test a paint colour|A painter wanted to try a new mix of blue paint away from the picture.|brushed a little paint on the ~|The dry sample showed a pale green.
hold the thread|A long piece of thread kept getting tangled.|wound it around the ~|The thread came off neatly when needed.
"""),
"rope":group("""
measure around a tree|A gardener near the gate wanted to know how wide the trunk was around.|wrapped the ~ around the trunk and marked the join|The marked length gave the distance around the tree.
hang the wet washing|The clean school shirts had nowhere to dry.|stretched the ~ between two posts|In the breeze the hanging shirts dried quickly.
tie up the little boat|A little boat was drifting away from the wooden dock.|tied the boat to a post with the ~|It stayed close to the dock.
draw a big circle|The team needed a round ring for a game in the sand.|held the ~ tight from a peg and walked around it|A stick at the end drew a circle.
raise the flag|The flag belonged at the very top of the pole.|pulled the ~ through the wheel at the top|The flag rose into the air.
carry the sticks|The narrow dry sticks kept slipping through small hands.|tied the sticks together with the ~|The whole bundle went home in one trip.
straighten the rows of seeds|The rows of seeds looked crooked.|pulled the ~ tight above the soil|The gardener planted a straight row along it.
hold the garden gate open|A spring kept closing the little green garden gate.|fastened the gate to a tree with the ~|The cart passed through without stopping.
teach a knot|The young sailors could not follow pictures of a knot in a book.|slowly tied a loop in the thick ~|The sailors copied each turn and made their own loops.
pull a toy wagon|The handle broke off a little red toy wagon.|looped the ~ around its front bar and pulled|The wagon rolled along again.
measure the depth of water|The class wanted to know how deep the pond was.|lowered a stone on the ~ to the bottom|The wet length showed the depth.
bring up a bucket|The old empty bucket lay at the bottom of the well.|lowered a hook on the ~ and caught the handle|The bucket came back up.
make a pattern|Small waves had to be drawn across the smooth sand.|laid the ~ in soft curves and traced it|A row of waves appeared on the beach.
keep the score|The players had no pencil or paper to mark the points.|made a knot in the ~ for every point|The number of knots gave the final score.
"""),
"map":group("""
find the nearest bakery|The group had only a few minutes to buy bread before dark.|compared the bakery marks on the ~|The closest shop was just around the corner.
find a flat path|A family with a heavy cart wanted to avoid steep hills.|looked for a level path on the ~|The family rolled easily along the valley.
save a journey|The children wanted a record of every stop on their school trip.|marked each stop on the ~ in order|The line of marks showed their whole journey.
help the class find north|The pupils from the town did not know which way was north.|matched the road on the ~ to the real road|The printed arrow pointed them north.
check the walking distance|A walker wondered how far away the village was from the station.|measured the road against the scale on the ~|The road was only two miles long.
avoid a closed bridge|A sign said the old wooden bridge was closed.|looked on the ~ for another crossing|The party crossed at a bridge upstream.
find drinking water|The tired campers needed to refill their bottles.|found the drinking fountain symbol on the ~|The campers reached the fountain and filled every bottle.
choose a meeting place|Two groups needed a place halfway between their two homes.|marked both homes on the ~ and traced the middle|A park in the middle suited both groups.
teach the river names|The pupils kept mixing up two rivers.|followed each river on the ~ from its name to the sea|The pupils could name them both.
check a train change|The visitors needed to catch a second train.|found where the two lines crossed on the ~|The visitors changed at the right station.
track a moving storm|The class was studying where a storm had gone after leaving town.|put each day's position on the ~|The marks showed the storm moving east.
find an old village name|The village by the lake had changed its name long ago.|unfolded the old ~ and read the faded letters|The children learnt the earlier name.
look for a shortcut|The usual walk around the park took too long.|spotted a path across the park on the ~|The group reached home ten minutes earlier.
divide the search|Two groups had looked in the same streets for a lost brown dog.|gave each team one side of the ~ to check|Every street was searched just once.
"""),
"clock":group("""
time an egg|The cook wanted a fresh egg boiled for three minutes.|watched the minute hand on the ~|The egg came out after exactly three minutes.
keep the turns fair|The older children took too long on the garden swing.|gave each child two minutes on the ~|The little ones got just as much time.
catch the morning bus|The visitors did not want to miss the morning bus home.|set the ~ to ring before the bus came|Everyone reached the stop early.
teach a child the hours|One pupil could not tell six from twelve.|moved the hands of the ~ to show both times|The pupil read the two hours correctly.
measure a pause|The actors in the play always began the next scene too soon.|counted five ticks of the ~ between scenes|The audience had time to clap.
compare two runners|The two runners could not run on the same day.|timed each runner with the same ~|The shorter time showed who was faster.
check a watch|A new pocket watch seemed to run too fast.|compared it with the station ~ at noon|The watch was already five minutes ahead.
wake the baker early|The baker had to get up before the sun came up.|set the alarm on the ~ for four|At four the baker woke and lit the oven.
help a musician keep time|A new pupil played the last line of the song much too quickly.|asked the pupil to play one note per tick of the ~|The whole tune kept a steady pace.
plan a call|Two friends lived in towns with different local times.|set the spare ~ to the other town's time|The call came while both friends were awake.
count drops in a minute|The gardener wondered how fast the garden tap was leaking.|counted drops until a minute passed on the ~|There were six drops in one minute.
leave a reminder|The bread dough in the bowl needed to rise for an hour.|set the bell on the ~ for an hour later|The cook heard it and checked the dough.
time a moving shadow|The class wanted to see how a tree's shadow moved each hour.|checked the ~ before marking each shadow|The hourly marks made a curve on the ground.
tell time in the dark|A child could not see the little hands after sunset.|listened to the chimes of the ~|Eight clear chimes meant it was eight.
"""),
"whistle":group("""
help a dog move sheep|The young sheepdog was waiting for a signal to work.|blew the familiar ~ twice|The dog drove the sheep into the field.
make a bird sound|The children needed a bird voice in their spring play.|played two short notes with the ~|The audience heard the little bird.
send a code|Two groups across a field had agreed on a special sound for yes.|gave three quick blows on the ~|The far group knew the answer was yes.
warn a passing cyclist|A cyclist was heading toward a deep puddle behind the bend.|blew a sharp warning on the ~|The cyclist slowed and went around the water.
help the lost group|Some walkers could hear a friend but could not see the path.|sounded the ~ at each turn of the path|The walkers followed the notes back.
signal a change|The dancers could not see when to turn around in the dance.|used one short note on the ~ at each turn|The dancers turned together.
find the wind|The wind was too light to move a heavy flag above the field.|held up the ~ by its thin silk cord|The loose cord drifted to one side.
quiet a busy hall|Nobody heard the teacher over the busy crowd at the show.|gave one loud blast on the ~|The talking stopped and the teacher could speak.
teach the band a rhythm|The band kept missing a short rest in the music.|played the rhythm on the ~ with a clear pause|The band copied the pause exactly.
cheer the winner|People at the back wanted the young winner to hear their joy.|played a happy little tune on the ~|The winner heard it and waved.
test the cave|A child wanted to hear a sound come back from the high rocks.|blew the ~ once toward the cave|A moment later the echo returned.
help a team count jumps|The children were losing track of their jumping game in the yard.|blew the ~ after every ten jumps|Five signals told them they had made fifty jumps.
check a leak|A long toy pipe would not hold enough air.|attached a ~ to the open end and blew through the pipe|When a hole was covered the note became clear.
call the next boat|The guests were ready for a boat ride across the lake.|gave the boatman the agreed signal on the ~|A boat left the far bank to pick them up.
"""),
"kite":group("""
show the wind direction|The sailors needed to know which way the wind was blowing.|let the ~ rise on its long line|The tail streamed away from the wind.
send a friendly sign|A friend across the park wanted a sign of welcome from the children.|flew the ~ with a big heart on it|The friend saw the heart and waved.
test a longer tail|A little paper flyer with short wings kept spinning around.|tied a longer tail to the ~|It flew steadily above the grass.
mark the fruit stall|Visitors could not find the fruit sellers at the village fair.|flew the green ~ above their stall|The crowd followed the green shape to the fruit.
measure a breeze|The class wanted to compare the wind in two fields by the sea.|flew the same ~ in each field|The line pulled harder in the second field.
shade a young plant|The young plant was wilting in the hot afternoon sun.|propped the ~ between the plant and the sun|A patch of shade fell over the leaves.
keep birds away|Birds had begun to eat the ripening grain in the field.|flew a hawk shaped ~ over the field|The birds flew away from the moving shape.
show a diamond shape|A pupil wanted to see a real shape with four equal sides.|laid the diamond shaped ~ on the desk|The pupil measured four equal sides.
dry a wet streamer|A long wet streamer lay on the grass.|tied it to the tail of the ~|The breeze dried the cloth in the air.
trace a pattern|A child wanted to cut another sail of exactly the same size.|laid the ~ on paper and traced the edges|The new sail fitted the frame.
test a knot|The scouts wondered which of two knots would slip under a steady pull.|tied the test knot to the ~ and let it fly|They saw the knot slide along the line.
signal a family picnic|The family had agreed to look for a red tail at lunch.|sent the ~ up with a red tail|The children came in for their sandwiches.
make a shadow dance|A child lying on the soft grass wanted a moving shadow.|steered the ~ back and forth across the sun|A dark shape danced across the grass.
lift a long ribbon|The team wanted their colours to fly above the field.|fastened a light ribbon to the ~|The ribbon fluttered high over the players.
"""),
"lamp":group("""
read a small label|The letters on a little glass jar were hard to see at dusk.|brought the ~ close to the label|The cook could read every letter.
find a lost glass bead|A tiny glass bead had fallen under a wooden chair.|shone the ~ low across the floor|The bead flashed in the light.
make a shadow show|The children had a large white sheet and some paper birds.|set the ~ behind the birds|Dark wings moved across the sheet.
guide guests to the steps|The stone steps at the door were hard to see at night.|hung the ~ beside the door|The guests saw every step.
signal across the lake|A friend on the other shore was waiting for a sign.|covered and uncovered the ~ three times|The friend saw the flashes and waved back.
find a hole in a paper wall|A thin paper wall had a tiny hole nobody could find.|held the ~ behind the wall|A dot of light showed where to put the patch.
help a plant grow|A young bean was growing in a dark corner of the room.|moved the grow ~ over the bean|The new leaves turned green in the light.
show a rainbow|The class wanted to see colours inside white light.|pointed the white ~ through a glass prism|A band of colours spread across the wall.
look inside an egg|A farmer wondered whether a dark brown shell had a crack.|held the egg in front of the ~|A thin bright line showed the crack.
enlarge a shadow|The puppet looked too small against the big white screen.|moved the ~ closer to the puppet|The shadow grew until it filled the screen.
stop a glare|A bright spot on the picture hid a smiling face.|moved the ~ to one side|The bright spot vanished and the face appeared.
count the visiting moths|The children wanted a closer look at the moths outside the kitchen.|set the ~ beside a white sheet|The moths gathered in the light and were easy to count.
mark a safe path|The path between the long tables was dark.|placed the ~ where it lit the narrow gap|People could see the way through.
show a reflection|A pupil wanted to see where a small mirror sent the light.|aimed the ~ at a small mirror|A bright patch appeared on the other wall.
""")}

assert len(MORE)==12 and len({s.goal for v in MORE.values()for s in v})==168
