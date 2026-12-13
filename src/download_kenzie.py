# -*- coding: utf-8 -*-
"""
download_kenzie.py - downloads the free MIDI files listed on https://kenziesmithpiano.com/anime-midi/

For PERSONAL use (training your own local model). The site says reproduction or distribution of the
arrangements without written consent is prohibited, so: don't re-upload or share the files, and think
about asking Kenzie Smith for permission before you publish a model or music made from them.

What it does
  * reads the page, finds every "MIDI" link and the song/series name above it
  * Google Drive links are downloaded by file id; Gumroad links are NOT downloaded (they can need a
    checkout page) - they are listed at the end so you can grab them by hand
  * checks that every download really is a MIDI file (starts with "MThd"), skips files you already have
  * waits a couple of seconds between downloads and stops early if Google starts refusing (quota)

Install once:   pip install requests beautifulsoup4
Run:            python download_kenzie.py --dry-run      (just lists what it found)
                python download_kenzie.py
Files go to ./data/anime/kenzie as kenzie_<series>_<song>.mid. That folder is inside your anime_only
group, so make_groups / events_prep pick the files up. They still need the piano/tempo filter, so next:
                python add_lofi.py --src ./data/anime/kenzie --min-piano 0.5
(add_lofi.py is the relaxed filter; despite its name it works for any folder) and then events_prep.py.
"""

import argparse
import csv
import os
import re
import sys
import time

import requests
from bs4 import BeautifulSoup

PAGE = "https://kenziesmithpiano.com/anime-midi/"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (personal MIDI downloader for a private study project)"}


def clean(text):
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r'[\\/:*?"<>|]+', "", text)[:70].strip(" .")


def parse_links(html):
    """Return [(series, song, url)] for every link whose text says MIDI."""
    soup = BeautifulSoup(html, "html.parser")
    series, song, out = "", "", []
    for el in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "a"]):
        if el.name == "h2":
            series, song = clean(el.get_text()), ""
        elif el.name in ("h3", "h4", "h5", "h6"):
            song = clean(el.get_text())
        elif el.name == "a" and el.get("href"):
            if re.fullmatch(r"\s*midi\s*", el.get_text(), re.I):
                out.append((series, song, el["href"].strip()))
    return out


def drive_id(url):
    m = re.search(
        r"drive\.google\.com/file/d/([\w-]+)", url) or re.search(r"[?&]id=([\w-]+)", url)
    return m.group(1) if m and "drive.google" in url else None


def fetch_drive(session, fid):
    urls = [f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t",
            f"https://drive.google.com/uc?export=download&id={fid}"]
    last = "no response"
    for u in urls:
        try:
            r = session.get(u, timeout=40)
        except requests.RequestException as e:
            last = str(e)
            continue
        if r.content[:4] == b"MThd":
            return r.content, "ok"
        last = f"HTTP {r.status_code}, not a MIDI (maybe Drive quota or a private file)"
    return None, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./data/anime/kenzie")
    ap.add_argument("--delay", type=float, default=2.5,
                    help="seconds between downloads")
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N links (0 = all)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    s = requests.Session()
    s.headers.update(HEADERS)
    r = s.get(PAGE, timeout=40)
    r.raise_for_status()
    links = parse_links(r.text)
    if a.limit:
        links = links[:a.limit]
    print(f"Found {len(links)} MIDI links on the page.")
    if not links:
        sys.exit("No links found - the page layout may have changed.")

    os.makedirs(a.out, exist_ok=True)
    rows, manual, fails_in_row = [], [], 0
    seen = set()
    for i, (series, song, url) in enumerate(links, 1):
        base = clean(f"{series} {song}") or f"song_{i}"
        name = "kenzie_" + base.replace(" ", "_") + ".mid"
        while name in seen:                               # same title twice -> number it
            name = name[:-4] + "_2.mid"
        seen.add(name)
        path = os.path.join(a.out, name)
        fid = drive_id(url)
        if not fid:
            manual.append((series, song, url))
            rows.append((name, "manual (not Google Drive)", url))
            continue
        if os.path.exists(path):
            rows.append((name, "already have", url))
            continue
        if a.dry_run:
            print(f"  would download {name}")
            continue
        data, msg = fetch_drive(s, fid)
        if data:
            with open(path, "wb") as fp:
                fp.write(data)
            rows.append((name, "downloaded", url))
            fails_in_row = 0
            print(f"[{i}/{len(links)}] {name}")
        else:
            rows.append((name, f"FAILED: {msg}", url))
            fails_in_row += 1
            print(f"[{i}/{len(links)}] FAILED {name}: {msg}")
            if fails_in_row >= 5:
                print("\n5 failures in a row - Google is probably limiting you. Wait a few hours and run again;"
                      " files you already have are skipped.")
                break
        time.sleep(a.delay)

    os.makedirs("logs", exist_ok=True)
    with open(os.path.join("logs", "kenzie_download_report.csv"), "w", newline="", encoding="utf-8") as fp:
        csv.writer(fp).writerows([("file", "result", "url")] + rows)
    done = sum(1 for r_ in rows if r_[1] == "downloaded")
    print(f"\nDownloaded {done}, report in logs/kenzie_download_report.csv")
    if manual:
        print(
            f"\n{len(manual)} links are not Google Drive (Gumroad etc.) - open them yourself:")
        for series, song, url in manual:
            print(f"  {series} - {song}: {url}")


if __name__ == "__main__":
    main()
