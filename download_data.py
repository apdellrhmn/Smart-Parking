"""
Download the public datasets of the Smart Parking project.

Both datasets are much bigger than what the project needs, so this script
downloads each archive once and copies out only the part we use:

  PKLot        9 groups (3 parking lots x 3 weather conditions), 6 days per
               group and 30 frames per day, with the XML file of every frame.
               The XML file holds the position of each parking space and
               whether the space is occupied.
  CNRPark+EXT  the "patch" version of the dataset: one small image per parking
               space. The CNRPark patches are already sorted into busy/ and
               free/ folders, the CNR-EXT patches are labelled in LABELS/*.txt.

Output (all of it stays out of Git, see .gitignore):

  data/raw/pklot/<lot>/<weather>/<day>/<frame>.jpg|.xml
  data/raw/cnrpark_ext/CNRPark+EXT.csv
  data/raw/cnrpark_ext/patches/<camera>/<busy|free>/*.jpg
  data/raw/cnrpark_ext/patches_ext/<WEATHER>/<day>/<camera>/*.jpg
  data/raw/cnrpark_ext/patches_ext_labels.txt

Usage:
  python download_data.py                # everything (~5 GB of disk)
  python download_data.py --skip-pklot   # only CNRPark+EXT (~50 MB)
  python download_data.py --skip-cnr     # only PKLot
  python download_data.py --clean        # delete the archives when done

The PKLot archive is 4.9 GB, so the first run takes a while. If it stops in the
middle, run the same command again: the download continues from where it
stopped and files that were already extracted are skipped.
"""

import argparse
import json
import os
import shutil
import tarfile
import urllib.request
import zipfile
from collections import defaultdict

PKLOT_URL = "https://www.inf.ufpr.br/vri/databases/PKLot.tar.gz"
CNR_RELEASE = ("https://github.com/fabiocarrara/deep-parking/releases/download/"
               "archive/")
CNR_CSV_URL = CNR_RELEASE + "CNRPark+EXT.csv"
CNR_PATCH_URL = CNR_RELEASE + "CNRPark-Patches-150x150.zip"
CNR_EXT_URL = CNR_RELEASE + "CNR-EXT-Patches-150x150.zip"

LOTS = ("PUCPR", "UFPR04", "UFPR05")
WEATHERS = ("Sunny", "Cloudy", "Rainy")
DAYS_PER_GROUP = 6      # 4 days train + 1 val + 1 test, see prepare_dataset.py
FRAMES_PER_DAY = 30     # frames are 5 minutes apart, we keep a spread of the day
MIN_FRAMES_PER_DAY = 20  # skip days that only have a handful of frames
EXT_PATCHES = 3000      # how many CNR-EXT patches to keep


def download(url, dest):
    """Download url to dest. Continue an interrupted download if there is one."""
    part = dest + ".part"
    if os.path.exists(dest):
        print("  already here: %s" % dest)
        return dest
    start = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(url)
    if start:
        req.add_header("Range", "bytes=%d-" % start)
        print("  resuming at %.0f MB" % (start / 1e6))
    with urllib.request.urlopen(req) as resp:
        if start and resp.status != 206:
            print("  server sent the file from the start")
            start = 0
            os.remove(part)
        done = start
        with open(part, "ab") as fh:
            while True:
                chunk = resp.read(1024 * 512)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if done // (100 * 1024 * 1024) > (done - len(chunk)) // (100 * 1024 * 1024):
                    print("  %.0f MB" % (done / 1e6))
    os.replace(part, dest)
    return dest


def pklot_inventory(tar_path):
    """List the frames of the PKLot archive, grouped by lot, weather and day.

    The archive is read once and the result is cached in a json file next to
    it, so a second run does not have to scan 4.9 GB again.
    Returns {("PUCPR", "Sunny"): {"2012-09-11": ["frame.jpg", ...]}}.
    """
    cache = os.path.join(os.path.dirname(tar_path), "pklot_files.json")
    if os.path.exists(cache):
        print("  reading the file list from cache")
        with open(cache) as fh:
            raw = json.load(fh)
        return {tuple(k.split("/")): v for k, v in raw.items()}

    inventory = defaultdict(lambda: defaultdict(list))
    print("  reading the archive file list (this takes a few minutes)")
    with tarfile.open(tar_path, "r|gz") as tf:
        for member in tf:
            parts = member.name.split("/")
            # PKLot/PKLot/<lot>/<weather>/<day>/<frame>.jpg
            if len(parts) != 6 or parts[0] != "PKLot" or parts[1] != "PKLot":
                continue
            if parts[2] not in LOTS or parts[3] not in WEATHERS:
                continue
            if parts[5].lower().endswith(".jpg"):
                inventory[(parts[2], parts[3])][parts[4]].append(parts[5])

    out = {"/".join(k): dict(v) for k, v in inventory.items()}
    with open(cache, "w") as fh:
        json.dump(out, fh)
    return dict(inventory)


def choose_days(frames_per_day):
    """Pick DAYS_PER_GROUP days, spread over the whole recording period."""
    days = sorted(frames_per_day)
    good = [d for d in days if len(frames_per_day[d]) >= MIN_FRAMES_PER_DAY]
    if not good:
        good = days
    if len(good) <= DAYS_PER_GROUP:
        return good
    step = (len(good) - 1) / float(DAYS_PER_GROUP - 1)
    return [good[int(round(i * step))] for i in range(DAYS_PER_GROUP)]


def keep_frames(frames):
    """Take FRAMES_PER_DAY frames, evenly spaced over the day."""
    frames = sorted(frames)
    if len(frames) <= FRAMES_PER_DAY:
        return frames
    step = len(frames) / float(FRAMES_PER_DAY)
    return [frames[int(i * step)] for i in range(FRAMES_PER_DAY)]


def pklot_plan(inventory):
    """Decide which frames we keep: {(lot, weather, day): [frames]}."""
    plan = {}
    for lot in LOTS:
        for weather in WEATHERS:
            frames_per_day = inventory.get((lot, weather), {})
            for day in choose_days(frames_per_day):
                plan[(lot, weather, day)] = keep_frames(frames_per_day[day])
    return plan


def extract_pklot(tar_path, out_dir, plan):
    """Copy the planned frames and their XML files out of the archive."""
    wanted = set()
    for (lot, weather, day), frames in plan.items():
        for frame in frames:
            base = "PKLot/PKLot/%s/%s/%s/%s" % (lot, weather, day, frame)
            wanted.add(base)
            wanted.add(base[:-4] + ".xml")

    copied = 0
    with tarfile.open(tar_path, "r|gz") as tf:
        for member in tf:
            if member.name not in wanted:
                continue
            # PKLot/PKLot/<lot>/... -> <lot>/...
            target = os.path.join(out_dir, "/".join(member.name.split("/")[2:]))
            if os.path.exists(target) and os.path.getsize(target) == member.size:
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            src = tf.extractfile(member)
            with open(target, "wb") as fh:
                shutil.copyfileobj(src, fh)
            copied += 1
            if copied % 200 == 0:
                print("  %d files" % copied)
    print("  extracted %d files to %s" % (copied, out_dir))


def extract_cnrpark(zip_path, out_dir):
    """Extract the CNRPark patches (cameras A and B, folder = label)."""
    copied = 0
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if not name.lower().endswith(".jpg"):
                continue
            target = os.path.join(out_dir, name)
            if os.path.exists(target):
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(name) as src, open(target, "wb") as fh:
                shutil.copyfileobj(src, fh)
            copied += 1
    print("  extracted %d CNRPark patches" % copied)


def extract_cnr_ext(zip_path, out_dir, labels_path, count):
    """Keep a sample of the CNR-EXT patches and write their label file.

    The archive has 145k patches (9 cameras, 6 months). We only need a test
    set for the cross-dataset experiment, so we take every n-th patch and
    write the labels of the patches we kept to a small text file.
    """
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(n for n in zf.namelist()
                       if n.lower().endswith(".jpg") and n.startswith("PATCHES/"))
        step = max(1, len(names) // count)
        picked = names[::step][:count]

        labels = {}
        if "LABELS/all.txt" in zf.namelist():
            for line in zf.read("LABELS/all.txt").decode("utf-8").splitlines():
                parts = line.rsplit(" ", 1)
                if len(parts) == 2:
                    labels[parts[0]] = parts[1].strip()

        copied = 0
        out_labels = []
        for name in picked:
            rel = name[len("PATCHES/"):]          # SUNNY/2016-01-15/camera7/x.jpg
            target = os.path.join(out_dir, rel)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if not os.path.exists(target):
                with zf.open(name) as src, open(target, "wb") as fh:
                    shutil.copyfileobj(src, fh)
                copied += 1
            if rel in labels:
                out_labels.append("%s %s" % (rel, labels[rel]))

    with open(labels_path, "w") as fh:
        fh.write("\n".join(out_labels) + "\n")
    print("  extracted %d CNR-EXT patches, %d labels"
          % (copied, len(out_labels)))


def main():
    parser = argparse.ArgumentParser(description="Download the project datasets")
    parser.add_argument("--raw", default="data/raw", help="output folder")
    parser.add_argument("--skip-pklot", action="store_true", help="do not download PKLot")
    parser.add_argument("--skip-cnr", action="store_true", help="do not download CNRPark+EXT")
    parser.add_argument("--clean", action="store_true", help="delete the archives at the end")
    args = parser.parse_args()

    downloads = os.path.join(args.raw, "_downloads")
    os.makedirs(downloads, exist_ok=True)
    cnr_dir = os.path.join(args.raw, "cnrpark_ext")

    if not args.skip_pklot:
        print("[1/2] PKLot")
        tar_path = download(PKLOT_URL, os.path.join(downloads, "PKLot.tar.gz"))
        inventory = pklot_inventory(tar_path)
        plan = pklot_plan(inventory)
        for (lot, weather, day), frames in sorted(plan.items()):
            print("  %-6s %-6s %s  %d frames" % (lot, weather, day, len(frames)))
        extract_pklot(tar_path, os.path.join(args.raw, "pklot"), plan)
        if args.clean:
            os.remove(tar_path)

    if not args.skip_cnr:
        print("[2/2] CNRPark+EXT")
        os.makedirs(cnr_dir, exist_ok=True)
        download(CNR_CSV_URL, os.path.join(cnr_dir, "CNRPark+EXT.csv"))
        patch_zip = download(CNR_PATCH_URL, os.path.join(downloads, "CNRPark-Patches.zip"))
        extract_cnrpark(patch_zip, os.path.join(cnr_dir, "patches"))
        ext_zip = download(CNR_EXT_URL, os.path.join(downloads, "CNR-EXT-Patches.zip"))
        extract_cnr_ext(ext_zip, os.path.join(cnr_dir, "patches_ext"),
                        os.path.join(cnr_dir, "patches_ext_labels.txt"), EXT_PATCHES)
        if args.clean:
            os.remove(patch_zip)
            os.remove(ext_zip)

    print("done")


if __name__ == "__main__":
    main()
