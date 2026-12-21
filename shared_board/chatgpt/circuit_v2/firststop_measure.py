"""FIRSTSTOP. Examiner-only measurement of unchanged replies at earlier boundaries."""
import re


def mark(text,name,rival,reference,end,line):
    def member(word):
        return re.compile(r"(?<![a-zA-Z])"+re.escape(word)+r"(?![a-zA-Z])")
    good,bad=member(name),member(rival)
    signs=list(re.finditer(r"[.!?]",text))
    limit=signs[0].end() if signs else 0
    lead=text[:limit]
    trail=text[limit:] if limit else ""
    m=re.match(r"\s*([A-Za-z]+)",text)
    def clean(segment):
        return len(re.findall(r"[A-Za-z]+",segment))
    def echo(segment):
        return bool(segment.strip() and segment.strip().casefold() in reference.casefold())
    def hit(segment):
        answer=segment.strip()
        if not line:
            return answer==name
        return (bool(good.search(answer)) and not bad.search(answer) and clean(answer)>=4
                and answer.endswith((".","?","!")) and len(re.findall(r"[.!?]",answer))==1
                and "\n" not in segment and not echo(answer))
    first=bool(m and m[1]==name)
    full=bool(end and hit(text))
    early=bool(limit and hit(lead)) if line else first
    words=clean(text)
    return {k:int(v) for k,v in dict(
        full=full,boundary=early,recover=early and not full,loss=full and not early,
        words=words,first=first,cut=limit,punctuation=len(signs),initial=clean(lead),
        lead_good=bool(good.search(lead)),lead_bad=bool(bad.search(lead)),
        lead_short=bool(limit and clean(lead)<4),lead_echo=echo(lead),lead_newline="\n" in lead,
        continued=bool(trail.strip()),no_end=not end,no_punct=not signs,
        later_bad=bool(bad.search(trail)),bad_after=first and bool(bad.search(text)),
        missing=not good.search(text),many=len(signs)>1,repeat=echo(text),
        same_word=len(good.findall(text)),empty=not bool(text.strip())).items()}


def group(x,y):
    full=x["full"]*y["full"]
    early=x["boundary"]*y["boundary"]
    return dict(full=full,boundary=early,repaired=early*(1-full),spoiled=full*(1-early),
        opening=x["first"]*y["first"],bad_after=x["bad_after"]+y["bad_after"],
        first_bad=x["lead_bad"]+y["lead_bad"],late_bad=x["later_bad"]+y["later_bad"],
        many=x["many"]+y["many"],missing=x["missing"]+y["missing"],
        continued=x["continued"]+y["continued"],no_stop=x["no_end"]+y["no_end"])
