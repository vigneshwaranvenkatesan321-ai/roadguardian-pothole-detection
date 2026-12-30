"""RDD2022 (India) -> YOLO dataset for pothole (D40) detection.

Download -> convert VOC XML -> leak-aware split -> audit -> data.yaml
"""
import argparse, collections, hashlib, io, json, random, shutil, time, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import requests
from PIL import Image

ARTICLE = "https://api.figshare.com/v2/articles/21431547"
IMG_EXT = {".jpg", ".jpeg", ".png"}


# ---------- download ----------
class HttpFile(io.RawIOBase):
    """Seekable file over HTTP range requests, so one country can be read out of the big zip."""

    def __init__(self, url, size, block=8 << 20):
        self.url, self.size, self.block, self.pos = url, size, block, 0
        self.s, self.cache = requests.Session(), collections.OrderedDict()

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.size)[whence]
        return self.pos

    def _get(self, i):
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        a = i * self.block
        b = min(a + self.block, self.size) - 1
        for attempt in range(6):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
                if r.status_code == 206 and len(r.content) == b - a + 1:
                    break
                err = f"HTTP {r.status_code}, {len(r.content)} bytes"
            except requests.RequestException as e:
                err = repr(e)
            time.sleep(2 ** attempt)
        else:
            raise IOError(f"range request failed: {err}")
        self.cache[i] = r.content
        if len(self.cache) > 4:
            self.cache.popitem(last=False)
        return r.content

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        done = 0
        while done < n:
            i, o = divmod(self.pos, self.block)
            chunk = self._get(i)[o:o + n - done]
            buf[done:done + len(chunk)] = chunk
            done += len(chunk)
            self.pos += len(chunk)
        return done


def extract_country(zf, out, country):
    """Copy <country>'s files out of an open zip, which may hold a nested per-country zip."""
    names = [i for i in zf.infolist() if not i.is_dir()]
    nested = [i for i in names if i.filename.lower().endswith(".zip") and country.lower() in i.filename.lower()]
    if nested:
        tmp = out / "nested.zip"
        with zf.open(nested[0]) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, 8 << 20)
        with zipfile.ZipFile(tmp) as z2:
            extract_country(z2, out, country)
        tmp.unlink()
        return
    want = [i for i in names if country.lower() in i.filename.lower()
            and Path(i.filename).suffix.lower() in IMG_EXT | {".xml"}]
    if not want:
        raise SystemExit(f"No {country} files in archive. First entries: {[i.filename for i in names[:10]]}")
    root = out.resolve()
    for k, i in enumerate(want):
        if not (out / i.filename).resolve().is_relative_to(root):
            raise SystemExit(f"Unsafe path in archive: {i.filename}")
        zf.extract(i, out)
        if k % 2000 == 0:
            print(f"  extracted {k}/{len(want)}", flush=True)


def download(raw, country):
    marker = raw / f".{country}.done"
    if marker.exists():
        return print("Dataset already downloaded:", raw)
    raw.mkdir(parents=True, exist_ok=True)
    r = requests.get(ARTICLE, timeout=60)
    r.raise_for_status()
    files = r.json()["files"]
    for f in files:
        print(f"  figshare file: {f['name']}  {f['size'] / 1e6:.0f} MB")
    zips = [f for f in files if f["name"].lower().endswith(".zip")]
    pick = next((f for f in zips if country.lower() in f["name"].lower()), None) or max(zips, key=lambda f: f["size"])
    # follow redirects once: figshare hands out a signed storage URL that supports ranges
    print(f"Reading {country} from {pick['name']} (only the parts needed)", flush=True)
    with zipfile.ZipFile(io.BufferedReader(HttpFile(pick["download_url"], pick["size"]), 1 << 20)) as zf:
        extract_country(zf, raw, country)
    marker.touch()


# ---------- convert ----------
def convert(xml_path, img_path, cls):
    """Return (yolo_lines, n_invalid, n_other_class). Uses the real image size, not the XML's."""
    with Image.open(img_path) as im:
        W, H = im.size
    lines, bad, other = [], 0, 0
    for o in ET.parse(xml_path).getroot().iter("object"):
        if (o.findtext("name") or "").strip() != cls:
            other += 1
            continue
        try:
            b = o.find("bndbox")
            x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        except (AttributeError, TypeError, ValueError):
            bad += 1
            continue
        x1, x2 = max(0, min(x1, W)), max(0, min(x2, W))
        y1, y2 = max(0, min(y1, H)), max(0, min(y2, H))
        if x2 - x1 < 1 or y2 - y1 < 1:
            bad += 1
            continue
        lines.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    return sorted(set(lines)), bad, other


# ---------- leak-aware split ----------
def dhash(p, n=16):
    with Image.open(p) as im:
        a = np.asarray(im.convert("L").resize((n + 1, n), Image.BILINEAR), dtype=np.int16)
    return np.packbits(a[:, 1:] > a[:, :-1])


def similar_pairs(H, thr):
    """Index pairs whose 256-bit hashes differ by <= thr bits."""
    pop = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    for i in range(len(H) - 1):
        d = pop[H[i + 1:] ^ H[i]].sum(1, dtype=np.int32)
        for j in np.nonzero(d <= thr)[0]:
            yield i, i + 1 + int(j)


def make_groups(items, thr):
    """Images that look alike (likely the same stretch of road) stay together.

    RDD2022 image numbers are shuffled, so neighbouring numbers say nothing about location.
    """
    parent = list(range(len(items)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    H = np.stack([it["hash"] for it in items])
    near = 0
    for a, b in similar_pairs(H, thr):
        near += 1
        parent[find(a)] = find(b)
    groups = collections.defaultdict(list)
    for k, it in enumerate(items):
        groups[find(k)].append(it)
    return list(groups.values()), near


def split_groups(groups, ratios, seed):
    """Greedy: biggest-need split first, balancing pothole images and total images."""
    rng = random.Random(seed)
    groups = sorted(groups, key=lambda g: g[0]["stem"])
    rng.shuffle(groups)
    groups.sort(key=lambda g: -sum(bool(i["lines"]) for i in g))
    tot = np.array([sum(bool(i["lines"]) for g in groups for i in g), sum(map(len, groups))], float)
    have = {s: np.zeros(2) for s in ratios}
    out = {s: [] for s in ratios}
    for g in groups:
        v = np.array([sum(bool(i["lines"]) for i in g), len(g)], float)
        s = min(ratios, key=lambda s: ((have[s] + v / 2) / np.maximum(tot * ratios[s], 1)) @ np.array([2.0, 1.0]))
        have[s] += v
        out[s] += g
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/content/rdd2022-raw")
    ap.add_argument("--out", default="/content/roadguardian-dataset")
    ap.add_argument("--country", default="India")
    ap.add_argument("--cls", default="D40")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--near-dup-bits", type=int, default=40, help="max differing bits (of 256) to call two images alike")
    ap.add_argument("--neg-ratio", type=float, default=1.0, help="train images without potholes per image with; -1 keeps all")
    ap.add_argument("--skip-download", action="store_true")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    if not a.skip_download:
        download(raw, a.country)

    xmls = {p.stem: p for p in raw.rglob("*.xml") if a.country.lower() in str(p.relative_to(raw)).lower()}
    imgs = {p.stem: p for p in sorted(raw.rglob("*")) if p.suffix.lower() in IMG_EXT
            and a.country.lower() in str(p.relative_to(raw)).lower()}
    # The challenge's own test images come without annotations: unusable for scoring.
    official_test = [s for s, p in imgs.items() if "test" in [x.lower() for x in p.parts] and s not in xmls]
    missing_xml = [s for s in imgs if s not in xmls and s not in set(official_test)]
    missing_img = [s for s in xmls if s not in imgs]

    items, rep, unreadable, seen, dupes = [], collections.Counter(), [], {}, []
    for stem in sorted(set(imgs) & set(xmls)):
        p = imgs[stem]
        try:
            lines, bad, other = convert(xmls[stem], p, a.cls)
            h = dhash(p)
        except Exception as e:
            unreadable.append(f"{stem}: {e!r}")
            continue
        rep["invalid_boxes_skipped"] += bad
        rep["other_class_boxes_ignored"] += other
        md5 = hashlib.md5(p.read_bytes()).hexdigest()
        if md5 in seen:
            dupes.append([seen[md5], stem])
            continue
        seen[md5] = stem
        items.append(dict(stem=stem, img=p, lines=lines, hash=h))
    if not items:
        raise SystemExit(f"No annotated images found under {raw}")

    groups, near = make_groups(items, a.near_dup_bits)
    splits = split_groups(groups, {"train": .70, "val": .15, "test": .15}, a.seed)
    if a.neg_ratio >= 0:  # val/test keep every image so precision is measured realistically
        pos = [i for i in splits["train"] if i["lines"]]
        neg = [i for i in splits["train"] if not i["lines"]]
        random.Random(a.seed).shuffle(neg)
        rep["train_background_images_left_out"] = max(0, len(neg) - int(len(pos) * a.neg_ratio))
        splits["train"] = pos + neg[:int(len(pos) * a.neg_ratio)]

    for d in ("images", "labels"):
        shutil.rmtree(out / d, ignore_errors=True)
    for s, its in splits.items():
        for d in ("images", "labels"):
            (out / d / s).mkdir(parents=True)
        for i in its:
            shutil.copy(i["img"], out / "images" / s / i["img"].name)
            (out / "labels" / s / f"{i['stem']}.txt").write_text("\n".join(i["lines"]) + ("\n" if i["lines"] else ""))
    (out / "data.yaml").write_text(f"path: {json.dumps(str(out.resolve()))}\ntrain: images/train\nval: images/val\n"
                                   "test: images/test\nnames:\n  0: pothole\n")

    # ---------- audit what is really on disk ----------
    audit = dict(rep, annotated_images=len(items), official_test_images_without_labels=len(official_test),
                 missing_xml=len(missing_xml), missing_image=len(missing_img), unreadable=unreadable,
                 exact_duplicates_removed=len(dupes), similar_pairs_kept_together=near,
                 groups=len(groups), largest_group=max(map(len, groups)), splits={})
    problems = []
    for s in splits:
        ims = {p.stem for p in (out / "images" / s).iterdir()}
        lbs = {p.stem: [l.split() for l in p.read_text().splitlines()] for p in (out / "labels" / s).iterdir()}
        invalid = sum(len(l) != 5 or l[0] != "0" or not all(0 <= float(v) <= 1 for v in l[1:])
                      or float(l[3]) <= 0 or float(l[4]) <= 0 for ls in lbs.values() for l in ls)
        audit["splits"][s] = dict(images=len(ims), pothole_boxes=sum(map(len, lbs.values())),
                                  images_with_potholes=sum(bool(l) for l in lbs.values()),
                                  images_without_potholes=sum(not l for l in lbs.values()),
                                  missing_labels=len(ims - set(lbs)), invalid_boxes=invalid)
        if ims != set(lbs): problems.append(f"{s}: images and labels do not match")
        if invalid: problems.append(f"{s}: {invalid} invalid boxes")
        if not any(lbs.values()): problems.append(f"{s}: no potholes")
    where = {i["stem"]: s for s, its in splits.items() for i in its}
    for g in groups:
        if len({where[i["stem"]] for i in g if i["stem"] in where}) > 1:
            problems.append("a group of similar images spans two splits")
            break
    if audit["largest_group"] > 0.3 * len(items):
        problems.append(f"largest group holds {audit['largest_group']} images: lower --near-dup-bits")
    audit["problems"] = problems
    (out / "audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
    if problems:
        raise SystemExit("AUDIT FAILED - do not train yet")
    print("AUDIT PASSED")


if __name__ == "__main__":
    main()
