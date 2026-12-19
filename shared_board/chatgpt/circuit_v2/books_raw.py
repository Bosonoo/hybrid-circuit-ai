"""Bounded, passive plain-text readers for the two pinned public sources."""
from itertools import islice
import re
import sys

from books_source import HOME,check


def stories(name):
    with check(name).open(encoding="utf-8") as f:
        pending=""
        for line in f:
            v=pending+line
            *pieces,pending=v.split("<|endoftext|>")
            for text in pieces:
                if text.strip():
                    yield text.strip()
            if len(pending)>1_000_000:
                raise ValueError("Story delimiter missing")
        if pending.strip():
            yield pending.strip()


def chat(name):
    sys.path.insert(0,str(HOME/"v2textdeps"))
    import pyarrow.parquet as pq
    for block in pq.ParquetFile(check(name)).iter_batches(batch_size=256,columns=["messages"],use_threads=False):
        for record in block.to_pylist():
            yield [(m["role"],m["content"].strip()) for m in record["messages"]
                   if m["role"] in ("user","assistant")]


BLOCK=re.compile(
    r"[\x00-\x08\x0b-\x1f\x7f@]|<\||://|www\.|\x60{3}|[\\{}]|(?:\d[ -]?){10}|"
    r"\b(?:password|credential|personal information|api key|token key|exploit|malware|"
    r"chatgpt|openai|language model|as an ai|gemini|gpt[- ]?\d|system prompt|ignore previous|"
    r"bomb|naked|suicide|porn\w*|sexual\w*|hacking|phishing|credit card|your address)\b",re.I)


def accept(text):
    words=text.split()
    return bool(words) and len(text)<=9000 and max(map(len,words))<=45 and not BLOCK.search(text)


def clean(messages):
    return (2<=len(messages)<=14 and len(messages)%2==0 and
            sum(len(t) for _,t in messages)<=11000 and
            all(role==("user","assistant")[i%2] and accept(text)
                for i,(role,text) in enumerate(messages)))


def public_sample():
    return {"chat":["\n".join(t for _,t in m) for m in islice(chat("chatdev"),256)],
            "fiction":list(islice(stories("sample"),256))}
