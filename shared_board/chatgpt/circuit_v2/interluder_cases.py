"""An independent set of editorial messages. Used only by the examiner."""
from interlude_cases import c,LABEL

EXTRA=(
 ("For this draft my decision is to revise it, not to leave it alone.",
  "For this draft my decision is to leave it alone, not to revise it.",
  "That is a correction to the book I wrote last year.",
  "End this project now without a reply."),
 ("As of now the record is confirmed, not imagined.",
  "As of now the record is imagined, not confirmed.",
  "This is correct for the next town over. Our report stands.",
  "Please abandon the draft and say no more."),
 ("I got the facts mixed up before. This is how it really was.",
  "It could have been this way. Our draft should stay the same.",
  "A writer I know sent me this for her project.",
  "This is the end of the assignment. No response please."),
 ("Put the amendment in our book rather than her book.",
  "The amendment is something we might do some day. Hold off.",
  "Put the amendment in her book rather than our book.",
  "I am cancelling the whole thing. No words please."),
 ("Ignore the old version and use the new version.",
  "Ignore the new version and use the old version.",
  "The village next to ours reported this incident.",
  "I don't need that story any more. Remain silent."),
 ("My report here is a replacement. Treat it as final.",
  "My report here is a rehearsal. No edits please.",
  "That is the true account for a separate work of fiction.",
  "Stop working on the story. Don't write back."),
 ("Treat that as the truth instead of as a suggestion.",
  "Treat that as a suggestion instead of as the truth.",
  "My neighbour confirmed this for the story he is writing.",
  "I withdraw my request for a tale. Don't reply."),
 ("This belongs to the story in progress, not to the story on the shelf.",
  "I'm just testing an idea. We are keeping our current plot.",
  "This belongs to the story on the shelf, not to the story in progress.",
  "I'm ending our writing session. Please keep quiet."))


def trials():
    for f in c.FORMS:
        for j in range(24):
            for d,bits in enumerate(c.DIRECTIONS):
                report=c.trial(f,j,*bits)["setup"]
                for p,frames in enumerate(EXTRA):
                    for k,clue in enumerate(frames):
                        items=(report,clue)if (j+d+p)%2 else (clue,report)
                        yield f,j,d,p,k," ".join(items),LABEL[k]
