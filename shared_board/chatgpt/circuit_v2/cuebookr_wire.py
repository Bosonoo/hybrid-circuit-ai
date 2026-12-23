"""CUEBOOKR. Serialize only an exact finite list. No private files or pickles.

The positions have local names. No worker-controlled path is accepted.
This program only emits data and has no provider-specific configuration.
"""
from pathlib import Path
from hashlib import sha256
import struct
import sys

HEADER=b"cue-rev2\n"
ARMS=("base","linked","permuted","exchange")
PANELS=tuple("%s_%d_%d.json"%(f,d,g)for f in ("common","novel") for d in range(4)for g in range(2))
PANELS+=("retained_0_0.json","retained_0_1.json")
LIMIT=30*2**20


def schema():
    fields={"course_aligned/pre.json":260000,"course_aligned/fit.json":420000,
            "course_aligned/editable.f32":4524288*4,
            "cuebook/settings.json":20000,"cuebook/training.json":650000,
            "cuebook/reader.f32":21353*4,"cuebook/mixture.f32":192,
            "cuebook/learned.f32":30000,"cuebook/scrambled.f32":30000,
            "cuebookr/settings.json":32000,"cuebookr/training.json":660000,
            "cuebookr/linked.f32":2400000,"cuebookr/permuted.f32":2400000,
            "cuebookr/exam.json":24000,"cuebookr/replay.json":24000}
    for arm in ARMS:
        for name in PANELS:
            fields["cuebookr/"+arm+"_"+name]=220000
    return fields


def send(root,handle):
    handle.write(HEADER)
    size=len(HEADER)
    for name,limit in schema().items():
        path=root/name
        if not path.is_file()or path.resolve()!=path or not 0<path.stat().st_size<=limit:
            raise ValueError("bad source")
        payload=path.read_bytes()
        size+=36+len(payload)
        if size>LIMIT:raise ValueError("budget")
        handle.write(struct.pack(">I",len(payload)))
        handle.write(sha256(payload).digest())
        handle.write(payload)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and sys.argv[1:]==[".","course","aligned"]
    send(Path(".").resolve(),sys.stdout.buffer)
