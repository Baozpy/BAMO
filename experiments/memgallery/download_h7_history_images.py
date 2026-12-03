#!/usr/bin/env python3
"""Fetch only the original image assets referenced by the locked H7 train histories."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tempfile

REPO = 'Ethan-Bei/Mem-Gallery'
REVISION = 'af912daba984e896e253016b7c7e334ef92c2a6f'


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def validate_raster(raw):
    from PIL import Image
    with Image.open(io.BytesIO(raw)) as im:
        require(im.format in ('JPEG', 'PNG', 'WEBP'), 'Unsupported image format')
        im.verify()
    with Image.open(io.BytesIO(raw)) as im:
        im.load()


def collect(cohort, split_path):
    import run_h7_history_probe_generation as h7
    import export_history_only_inputs as exporter
    s = h7.validate_lock(cohort)
    raw = split_path.read_bytes()
    require(digest(raw) == s['split_lock_sha256'], 'Split lock hash mismatch')
    split = json.loads(raw)
    require(split['revision'] == REVISION, 'Dataset revision differs from prior experiments')
    obs = h7.load(cohort / 'observations.json')
    paths = []
    for o in obs:
        scenario, sid = o['scenario'], o['session_id']
        require(split['membership'][scenario] == 'train' and scenario not in s['excluded_scenarios'], 'Non-eligible scenario')
        for m in o['memories']:
            p = exporter.normalize(m['path'])
            parts = p.split('/')
            require(len(parts) == 4 and parts[2] == scenario and parts[3].startswith(sid + '_IMG_'), 'Image path does not match locked session: ' + p)
            paths.append(p)
    require(len(paths) == len(set(paths)) == 17, 'Expected exactly 17 distinct locked image paths')
    return paths


def destination(root, rel):
    p = root / rel
    require(p.resolve().is_relative_to(root.resolve()), 'Image path escapes root')
    return p


def fetch(root, paths, download):
    entries = []
    for rel in paths:
        p = destination(root, rel)
        # A pinned Hub cache file is the reference; never infer from compressed derivatives.
        raw = Path(download(repo_id=REPO, repo_type='dataset', revision=REVISION, filename=rel)).read_bytes()
        validate_raster(raw)
        if p.exists():
            require(p.is_file() and p.read_bytes() == raw, 'Existing image differs from pinned source; preserve it and investigate: ' + str(p))
            status = 'verified_existing'
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive creation prevents replacing an existing original.
            with p.open('xb') as f:
                f.write(raw)
            status = 'downloaded'
        require(p.read_bytes() == raw, 'Local image verification failed')
        entries.append(dict(path=rel, sha256=digest(raw), bytes=len(raw)))
        print(f'{status} | {rel} | {len(raw)} bytes', flush=True)
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort', type=Path, default=Path('results/memgallery/history_evaluation_cohort_v2'))
    p.add_argument('--split-lock', type=Path, default=Path('results/memgallery/structural_audit/scenario_split.json'))
    p.add_argument('--data', type=Path, default=Path('data/memgallery'))
    p.add_argument('--manifest', type=Path, default=Path('results/memgallery/history_evaluation_assets_v1.json'))
    p.add_argument('--plan', action='store_true')
    a = p.parse_args()
    paths = collect(a.cohort, a.split_lock)
    print(f'{REPO} @ {REVISION} | {len(paths)} locked train images')
    if a.plan:
        for rel in paths:
            print(('present' if destination(a.data, rel).is_file() else 'missing') + ' | ' + rel)
        print('Plan only; no downloads, no inference.')
        return
    from huggingface_hub import hf_hub_download
    entries = fetch(a.data, paths, hf_hub_download)
    data = dict(repo=REPO, revision=REVISION, cohort_sha256=digest((a.cohort/'summary.json').read_bytes()), split_lock_sha256=digest(a.split_lock.read_bytes()), images=entries, model_calls=0)
    content = (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False)+'\n').encode()
    a.manifest.parent.mkdir(parents=True, exist_ok=True)
    if a.manifest.exists():
        require(a.manifest.read_bytes() == content, 'Existing image manifest differs; no overwrite')
    else:
        with a.manifest.open('xb') as f:
            f.write(content)
    print(f'Verified {len(entries)}/{len(paths)} original images | manifest: {a.manifest} | no model calls')


if __name__ == '__main__':
    main()
