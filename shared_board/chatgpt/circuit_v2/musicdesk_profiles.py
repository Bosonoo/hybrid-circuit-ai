"""MUSICDESK. Frozen graph combinations, word state and parameter counts."""
PLAN={"echo":("mixed","echo"),"carry":("mixed","carry"),
      "linked":("linked",None),"held":("held",None),"weave":("held","carry")}


def size(a):
    base,correction=PLAN[a]
    return 52638413+87266*(base=="held")+580*bool(correction)


def state(a):return 44581+15*bool(PLAN[a][1])
