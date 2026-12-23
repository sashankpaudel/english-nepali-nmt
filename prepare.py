"""Clean raw parallel text and write data/train.en, data/train.ne.

Each input folder holds text.en and text.ne. Any training pair whose English or
Nepali side appears in the held-out files is dropped.
"""
import argparse
import re
import unicodedata
from collections import Counter
from pathlib import Path

DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def lines(path):
    return [" ".join(unicodedata.normalize("NFC", x).split()) for x in Path(path).read_text(encoding="utf8").split("\n")]


def key(text):
    return re.sub(r"[\W_]+", "", text.lower())


def reason_to_drop(en, ne):
    n, m = len(en.split()), len(ne.split())
    if not (3 <= n <= 40 and 2 <= m <= 40):
        return "length"
    if not 0.4 <= m / n <= 1.8:
        return "length ratio"
    latin = len(re.findall(r"[A-Za-z]", en))
    nepali = len(re.findall(r"[\u0900-\u097F]", ne))
    if latin < 0.6 * len(en.replace(" ", "")) or nepali < 0.7 * len(ne.replace(" ", "")):
        return "wrong script"
    if sorted(re.findall(r"\d+", en)) != sorted(re.findall(r"\d+", ne.translate(DIGITS))):
        return "numbers differ"
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--held-out", nargs="*", default=[])
    p.add_argument("--out", type=Path, default=Path("data"))
    a = p.parse_args()
    blocked = {key(x) for f in a.held_out for x in lines(f)}
    seen_en, seen_ne, kept, dropped = set(), set(), [], Counter()
    for folder in a.folders:
        before = len(kept)
        en, ne = lines(folder / "text.en"), lines(folder / "text.ne")
        if len(en) != len(ne):
            raise ValueError(f"{folder} is not aligned")
        for x, y in zip(en, ne):
            why, kx, ky = reason_to_drop(x, y), key(x), key(y)
            if not why and (kx in blocked or ky in blocked):
                why = "in test data"
            if not why and (kx in seen_en or ky in seen_ne):
                why = "duplicate"
            if why:
                dropped[why] += 1
                continue
            seen_en.add(kx)
            seen_ne.add(ky)
            kept.append((x, y))
        print(folder.name, len(kept) - before, "kept of", len(en))
    print("dropped", dict(dropped))
    for i, lang in enumerate(("en", "ne")):
        (a.out / f"train.{lang}").write_text("\n".join(k[i] for k in kept) + "\n", encoding="utf8")
    print("total", len(kept))


if __name__ == "__main__":
    main()
