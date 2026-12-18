"""
Download CityArtery (Mendeley Data ftzzmh2cmt, version 1, CC BY 4.0) on the rented machine and check
every file against the SHA-256 the repository lists. Run on the machine only:

    python download.py /workspace/cityartery/meta/dataset.json /workspace/cityartery/raw

Files land in raw/<folder path>/<file name>; a manifest (name, folder, size, sha256, ok) is written to
raw/manifest.json. Files with identical content in several folders are kept once per folder (the
manifest says which are duplicates).
"""

import hashlib
import json
import os
import sys
import urllib.request


def folder_paths(folders):
    by_id = {f["id"]: f for f in folders}

    def path(fid):
        parts = []
        while fid in by_id:
            parts.append(by_id[fid]["name"])
            fid = by_id[fid].get("parent_id")
        return "/".join(reversed(parts))
    return {fid: path(fid) for fid in by_id}


def main(meta, out):
    d = json.load(open(meta))
    folders = json.load(open(os.path.join(os.path.dirname(meta), "folders.json")))
    paths = folder_paths(folders)
    manifest = []
    for f in d["files"]:
        cd = f["content_details"]
        folder = paths.get(f["folder_id"], "")
        target = os.path.join(out, folder, f["filename"])
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if not os.path.exists(target) or os.path.getsize(target) != cd["size"]:
            req = urllib.request.Request(cd["download_url"], headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=300) as r, open(target + ".part", "wb") as w:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    w.write(chunk)
            os.replace(target + ".part", target)
        h = hashlib.sha256(open(target, "rb").read()).hexdigest()
        manifest.append({"file": f["filename"], "folder": folder, "size": os.path.getsize(target),
                         "sha256": h, "ok": h == cd["sha256_hash"]})
        print(f"{'ok ' if h == cd['sha256_hash'] else 'BAD'} {folder}/{f['filename']} {os.path.getsize(target):,}", flush=True)
    seen = {}
    for m in manifest:
        m["duplicate_of"] = seen.get(m["sha256"])
        seen.setdefault(m["sha256"], f"{m['folder']}/{m['file']}")
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print(f"{sum(m['ok'] for m in manifest)}/{len(manifest)} files verified, "
          f"{len(seen)} distinct contents, {sum(m['size'] for m in manifest) / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
