from __future__ import annotations

"""Fetch public hard-negative images for termite detector fine-tuning.

The downloaded images are used as empty-label YOLO detection negatives. The
script keeps a manifest with source URLs and licenses so public data remains
traceable.
"""

import argparse
import hashlib
import random
import time
from io import BytesIO
from pathlib import Path
from urllib.parse import quote, urlparse

import requests
from PIL import Image, ImageOps

from common import write_rows

UA = "termite-identification-research/0.1 (+https://github.com/yyq309/termite-identification)"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

PEBBLE_TREE_URL = "https://api.github.com/repos/jeffThompson/Pebble-Dataset/git/trees/master?recursive=1"
PEBBLE_RAW = "https://raw.githubusercontent.com/jeffThompson/Pebble-Dataset/master/{path}"

INAT_OBS_URL = "https://api.inaturalist.org/v1/observations"
INAT_TAXA = {
    "ants_formicidae": 47336,
    "beetles_coleoptera": 47208,
    "true_bugs_hemiptera": 47744,
    "flies_diptera": 47822,
    "grasshoppers_orthoptera": 47651,
}

COMMONS_CATEGORIES = {
    "gravel_commons": "Gravel",
    "pebbles_commons": "Pebbles",
    "shadows_commons": "Shadows",
    "sunlight_reflections_commons": "Sunlight reflections",
    "rust_commons": "Rust",
}
COMMONS_API = "https://commons.wikimedia.org/w/api.php"


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": UA})
    return s


def _safe_name(text: str) -> str:
    keep = []
    for ch in text:
        if ch.isalnum() or ch in "-_.":
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep).strip("_")[:120] or "image"


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:12]


def _save_image(data: bytes, dst: Path, max_side: int, min_side: int) -> bool:
    try:
        with Image.open(BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            if min(im.size) < min_side:
                return False
            if max(im.size) > max_side:
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            dst.parent.mkdir(parents=True, exist_ok=True)
            im.save(dst, quality=92)
            return True
    except Exception:
        return False


def _download_image(session: requests.Session, url: str, dst: Path, max_side: int, min_side: int) -> bool:
    try:
        r = session.get(url, timeout=30)
        r.raise_for_status()
    except requests.RequestException:
        return False
    return _save_image(r.content, dst, max_side=max_side, min_side=min_side)


def fetch_pebbles(session: requests.Session, out: Path, limit: int, max_side: int, min_side: int, seed: int) -> list[dict]:
    rows: list[dict] = []
    r = session.get(PEBBLE_TREE_URL, timeout=30)
    r.raise_for_status()
    files = [
        item["path"]
        for item in r.json().get("tree", [])
        if item.get("type") == "blob"
        and item.get("path", "").startswith("PebbleImages/")
        and Path(item["path"]).suffix.lower() in IMG_EXTS
    ]
    random.Random(seed).shuffle(files)
    for path in files:
        if len(rows) >= limit:
            break
        url = PEBBLE_RAW.format(path=quote(path, safe="/"))
        dst = out / "04_pebbles_stones" / "pebble_dataset" / f"pebble_{len(rows):04d}_{Path(path).name}.jpg"
        if _download_image(session, url, dst, max_side=max_side, min_side=min_side):
            rows.append(
                {
                    "output": str(dst),
                    "category": "pebbles_stones",
                    "provider": "Pebble Dataset",
                    "source_url": url,
                    "license": "GPL-3.0",
                    "author": "Jeff Thompson",
                    "notes": "Pebble-Dataset GitHub sample",
                }
            )
    return rows


def fetch_inaturalist(
    session: requests.Session,
    out: Path,
    per_taxon: int,
    max_side: int,
    min_side: int,
    seed: int,
    licenses: list[str],
) -> list[dict]:
    rows: list[dict] = []
    rng = random.Random(seed)
    for taxon_name, taxon_id in INAT_TAXA.items():
        got = 0
        pages = list(range(1, 25))
        rng.shuffle(pages)
        for page in pages:
            if got >= per_taxon:
                break
            for license_code in licenses:
                params = {
                    "taxon_id": taxon_id,
                    "photos": "true",
                    "quality_grade": "research",
                    "photo_license": license_code,
                    "per_page": 30,
                    "page": page,
                    "order_by": "created_at",
                    "order": "desc",
                }
                try:
                    r = session.get(INAT_OBS_URL, params=params, timeout=30)
                    r.raise_for_status()
                except requests.RequestException:
                    continue
                for obs in r.json().get("results", []):
                    if got >= per_taxon:
                        break
                    taxon = obs.get("taxon") or {}
                    ancestry = str(taxon.get("ancestry", ""))
                    scientific = str(taxon.get("name", ""))
                    common = str(taxon.get("preferred_common_name", ""))
                    text = f"{scientific} {common}".lower()
                    if "termite" in text or "white ant" in text or "81769" in ancestry:
                        continue
                    for photo in obs.get("photos", []):
                        if got >= per_taxon:
                            break
                        url = photo.get("url") or photo.get("medium_url") or ""
                        if not url:
                            continue
                        url = url.replace("square.", "medium.")
                        h = _hash_bytes(f"{obs.get('id')}_{photo.get('id')}_{url}".encode())
                        dst = out / "05_other_insects" / taxon_name / f"{taxon_name}_{got:04d}_{h}.jpg"
                        if _download_image(session, url, dst, max_side=max_side, min_side=min_side):
                            got += 1
                            rows.append(
                                {
                                    "output": str(dst),
                                    "category": "other_insects",
                                    "provider": "iNaturalist API",
                                    "source_url": f"https://www.inaturalist.org/observations/{obs.get('id')}",
                                    "license": photo.get("license_code") or license_code,
                                    "author": photo.get("attribution") or obs.get("user", {}).get("login", ""),
                                    "notes": f"{taxon_name}; {scientific}",
                                }
                            )
                time.sleep(0.2)
    return rows


def _commons_files(session: requests.Session, category: str, limit: int) -> list[dict]:
    params = {
        "action": "query",
        "format": "json",
        "generator": "categorymembers",
        "gcmtitle": f"Category:{category}",
        "gcmtype": "file",
        "gcmlimit": min(50, max(1, limit * 3)),
        "prop": "imageinfo",
        "iiprop": "url|extmetadata",
    }
    try:
        r = session.get(COMMONS_API, params=params, timeout=30)
        r.raise_for_status()
    except requests.RequestException:
        return []
    pages = (r.json().get("query") or {}).get("pages") or {}
    return list(pages.values())


def fetch_commons(session: requests.Session, out: Path, per_category: int, max_side: int, min_side: int, seed: int) -> list[dict]:
    rows: list[dict] = []
    rng = random.Random(seed)
    for slug, category in COMMONS_CATEGORIES.items():
        pages = _commons_files(session, category, per_category)
        rng.shuffle(pages)
        got = 0
        for page in pages:
            if got >= per_category:
                break
            info = (page.get("imageinfo") or [{}])[0]
            url = info.get("url", "")
            if not url or Path(urlparse(url).path).suffix.lower() not in IMG_EXTS:
                continue
            meta = info.get("extmetadata") or {}
            license_short = (meta.get("LicenseShortName") or {}).get("value", "")
            artist = (meta.get("Artist") or {}).get("value", "")
            credit = (meta.get("Credit") or {}).get("value", "")
            dst = out / "06_open_visual_distractors" / slug / f"{slug}_{got:04d}_{_safe_name(page.get('title', 'image'))}.jpg"
            if _download_image(session, url, dst, max_side=max_side, min_side=min_side):
                got += 1
                rows.append(
                    {
                        "output": str(dst),
                        "category": slug,
                        "provider": "Wikimedia Commons API",
                        "source_url": info.get("descriptionurl", "") or url,
                        "license": license_short,
                        "author": artist or credit,
                        "notes": f"Category:{category}",
                    }
                )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/hard_negative_pool/open_negatives_round03"))
    ap.add_argument("--manifest", type=Path, default=Path("data/hard_negative_pool/open_negatives_round03_manifest.csv"))
    ap.add_argument("--pebbles", type=int, default=80)
    ap.add_argument("--inat-per-taxon", type=int, default=30)
    ap.add_argument("--commons-per-category", type=int, default=20)
    ap.add_argument("--max-side", type=int, default=960)
    ap.add_argument("--min-side", type=int, default=160)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-pebbles", action="store_true")
    ap.add_argument("--skip-inat", action="store_true")
    ap.add_argument("--skip-commons", action="store_true")
    args = ap.parse_args()

    session = _session()
    rows: list[dict] = []
    if not args.skip_pebbles and args.pebbles > 0:
        print(f"Fetching Pebble Dataset samples: {args.pebbles}")
        rows.extend(fetch_pebbles(session, args.out, args.pebbles, args.max_side, args.min_side, args.seed))
    if not args.skip_inat and args.inat_per_taxon > 0:
        print(f"Fetching iNaturalist non-termite insects: {args.inat_per_taxon} per taxon")
        rows.extend(fetch_inaturalist(session, args.out, args.inat_per_taxon, args.max_side, args.min_side, args.seed, ["CC-BY", "CC0"]))
    if not args.skip_commons and args.commons_per_category > 0:
        print(f"Fetching Wikimedia Commons distractors: {args.commons_per_category} per category")
        rows.extend(fetch_commons(session, args.out, args.commons_per_category, args.max_side, args.min_side, args.seed))

    fields = ["output", "category", "provider", "source_url", "license", "author", "notes"]
    write_rows(args.manifest, rows, fields)
    print(f"Wrote {len(rows)} images")
    print(f"Manifest: {args.manifest}")


if __name__ == "__main__":
    main()
