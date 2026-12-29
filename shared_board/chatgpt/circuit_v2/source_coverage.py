"""Recount the published measurement lists and validate the availability table.

This program only needs the public snapshot. It verifies names, digest lists,
partitions and arithmetic. Local availability is reported by the separate
private byte audit and cannot be established from Git alone.
"""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

METRICS = Path(__file__).resolve().parent / "metrics"
MAIN = "808bdc9d6e71110a5349c2be30a8281c2ccb037cd4919054d02976c3d0fdc60a"
EXTRA = "0ebb835974d3963481470ff50260b7b4e79e6aaaba9a98aa23274bb23b4f8fff"
VERIFIED = ("original", "earlier_copy", "reconstructed", "same_bytes_elsewhere")
PENDING = ("known_missing", "transfer_receipt_only", "folder_record_only")
FIELDS = ("table", "listed", "distinct_digests") + VERIFIED + PENDING


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def checked_json(name, digest):
    # Published blobs use LF. A Windows checkout can have CRLF on disk.
    source = (METRICS / name).read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(source).hexdigest() == digest, "Changed " + name)
    return json.loads(source)


def manifest():
    initial = checked_json("measurement_index.json", MAIN)
    extra = checked_json("supplement_index.json", EXTRA)
    require(extra["main"] == MAIN and len(initial) == 21 and len(extra["parts"]) == 7,
            "Original and supplemental lists")
    for name, entry in sorted(initial.items()):
        yield name, entry["sha256"], entry["count"]
    for entry in extra["parts"]:
        yield entry["file"], entry["digest"], entry["count"]


def entries(data, expected):
    require(isinstance(data, dict) and len(data) == expected, "Table length")
    for name, digest in data.items():
        require(re.fullmatch(r"[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*", name)
                and ".." not in name and not name.startswith("./"), "Unexpected key")
        require(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest),
                "Invalid expected digest")
        yield name, digest


def tally(row, name, listed, distinct):
    require(tuple(row) == FIELDS and row["table"] == name, "Table identity")
    for field in FIELDS[1:]:
        require(isinstance(row[field], str) and re.fullmatch("0|[1-9][0-9]*", row[field]),
                "Invalid count in " + field)
    result = Counter({key: int(row[key]) for key in VERIFIED + PENDING})
    require(int(row["listed"]) == sum(result.values()) == listed, "Unbalanced partition")
    require(int(row["distinct_digests"]) == distinct, "Distinct digest count")
    return result


def audit(rows, parts, read):
    keys, fingerprints, seen = set(), set(), set()
    totals = Counter()
    by_list = {"original": Counter(), "supplement": Counter()}
    for row, (name, digest, count) in zip(rows, parts, strict=True):
        require(re.fullmatch(r"(?:source_digests|supplement_inputs)(?:_[0-9]+)?\.json", name)
                and name not in seen, "Index file identity")
        seen.add(name)
        distinct = set()
        for key, value in entries(read(name, digest), count):
            require(key not in keys, "Repeated record name")
            keys.add(key)
            distinct.add(value)
        fingerprints.update(distinct)
        counts = tally(row, name, count, len(distinct))
        totals.update(counts)
        by_list["original" if name.startswith("source_") else "supplement"].update(counts)
    return len(keys), len(fingerprints), totals, by_list


def report():
    # Keep the local audit figures fixed even if two rows are changed in
    # opposite directions and still produce the same overall totals.
    table = (METRICS / "source_coverage_01.csv").read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(table).hexdigest() ==
            "bed855291f0de4cf0660bb0a2cf6be26e63811bc25f7c886afcebce068b33b42",
            "Changed coverage report")
    rows = csv.DictReader(table.decode("ascii").splitlines())
    paths, hashes, totals, groups = audit(rows, manifest(), checked_json)
    require(paths == 193888 and hashes == 191133
            and sum(groups["original"].values()) == 145288
            and sum(groups["supplement"].values()) == 48600, "Published universe")
    require(totals == EXPECTED, "Recorded coverage")
    print(paths, "distinct published names and", hashes, "distinct expected digests")
    for group, counts in groups.items():
        print(group, dict(counts))
    print("Recorded local matches", sum(totals[k] for k in VERIFIED), "of", paths)
    print("Count check only. The local byte check needs the private records.")


EXPECTED = Counter(original=189924, earlier_copy=216, reconstructed=68,
                   same_bytes_elsewhere=358, known_missing=279,
                   transfer_receipt_only=2567, folder_record_only=476)

if __name__ == "__main__":
    report()
