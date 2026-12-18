import csv
MARGINS = ("0", "0.25", "0.50", "0.75", "1.00")


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        out = csv.DictWriter(stream, fieldnames=list(records[0]))
        out.writeheader()
        out.writerows(records)


def pick(rows, **values):
    hits = [row for row in rows if all(row[k] == str(v) for k, v in values.items())]
    if len(hits) != 1:
        raise ValueError(f"expected one row for {values}, found {len(hits)}")
    return hits[0]


def sign(l, u, margin=0):
    if l > 0 and l >= margin:
        return 1
    if u < 0 and u <= -margin:
        return -1
    return 0


