#!/usr/bin/env python3
"""Fetch only locked training pilot images and export a visual review bundle."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tempfile
import zipfile

REPO = 'Ethan-Bei/Mem-Gallery'
REVISION = 'af912daba984e896e253016b7c7e334ef92c2a6f'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def safe_path(value):
    require(isinstance(value, str) and not any(c in value for c in '\\:%?#') and
            not any(ord(c) < 32 or ord(c) == 127 for c in value), 'Unsafe path characters')
    parts = value.split('/')
    require(len(parts) == 4 and parts[:2] == ['data', 'image'] and
            all(p not in ('', '.', '..') for p in parts), f'Unsafe image path: {value}')
    require(PurePosixPath(value).suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}, 'Unsupported image extension')
    return value


def verify(prepared, audit):
    plan = json.loads((audit / 'pilot_plan.json').read_text())
    require(plan['repo'] == REPO and plan['revision'] == REVISION, 'Dataset lock mismatch')
    expected = {'config.json', 'evaluation_queries.json', 'image_manifest.csv', 'observations.json', 'scope_review.csv', 'summary.json'}
    require(set(plan['prepared_hashes']) == expected, 'Prepared hash set mismatch')
    for name, digest in plan['prepared_hashes'].items():
        require(sha((prepared / name).read_bytes()) == digest, f'Prepared hash mismatch: {name}')
    require(sha((audit / 'scope_review_audited.csv').read_bytes()) == plan['review_sha256'], 'Review hash mismatch')
    require(sha((audit / 'pilot_image_manifest.csv').read_bytes()) == plan['image_manifest_sha256'], 'Manifest hash mismatch')
    config = json.loads((prepared / 'config.json').read_text())
    summary = json.loads((prepared / 'summary.json').read_text())
    require(config['split'] == 'train' and config['revision'] == REVISION, 'Not locked training data')
    expected_episodes = [r['scenario'] + '::' + r['session_id'] for r in summary['pilot_candidates']]
    require(plan['episode_ids'] == expected_episodes and len(set(expected_episodes)) == 3, 'Pilot episode mismatch')
    obs = json.loads((prepared / 'observations.json').read_text())
    expected_rows = [(o['episode_id'], m['image_id'], m['path']) for o in obs if o['episode_id'] in expected_episodes for m in o['memories']]
    rows = read_csv(audit / 'pilot_image_manifest.csv')
    actual_rows = [(r['episode_id'], r['image_id'], safe_path(r['source_path'])) for r in rows]
    require(len(actual_rows) == len(set(actual_rows)) == 9 and set(actual_rows) == set(expected_rows), 'Pilot image mismatch')
    require(len({r['source_path'] for r in rows}) == 9, 'Duplicate image paths')
    for r in rows:
        require(r['source_path'].split('/')[2] == r['episode_id'].split('::')[0], 'Scenario/image mismatch')
    return plan, rows


def encode(raw):
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(raw)) as original:
        rgb = ImageOps.exif_transpose(original).convert('RGB')
        size = rgb.size
        rgb.thumbnail((128, 128), Image.Resampling.LANCZOS)
        low = io.BytesIO()
        rgb.save(low, format='JPEG', quality=90)
        return low.getvalue(), size, rgb.size


def export(data, output, rows, plan, download):
    from PIL import __version__ as pillow_version
    require(not output.exists(), f'Output exists: {output}')
    data.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    root = data.resolve()
    records = []
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        temp_zip = Path(tmp) / 'review.zip'
        with zipfile.ZipFile(temp_zip, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for row in rows:
                rel = safe_path(row['source_path'])
                local = data / rel
                require(local.resolve().is_relative_to(root), f'Local path escapes data root: {local}')
                if download:
                    from huggingface_hub import hf_hub_download
                    downloaded = Path(hf_hub_download(repo_id=REPO, repo_type='dataset', revision=REVISION, filename=rel, local_dir=str(data)))
                    require(downloaded.resolve() == local.resolve(), 'Unexpected downloaded path')
                require(local.is_file() and local.resolve().is_relative_to(root), f'Missing or unsafe image: {local}')
                raw = local.read_bytes()
                low, (width, height), (lw, lh) = encode(raw)
                suffix = rel.removeprefix('data/image/')
                raw_name = 'original/' + suffix
                low_name = 'L/' + str(PurePosixPath(suffix).with_suffix('.jpg'))
                require(raw_name not in z.namelist() and low_name not in z.namelist(), 'Duplicate archive member')
                z.writestr(raw_name, raw)
                z.writestr(low_name, low)
                records.append(dict(**row, original_archive_path=raw_name, low_archive_path=low_name,
                                    original_sha256=sha(raw), low_sha256=sha(low), original_bytes=len(raw), low_bytes=len(low),
                                    original_size=[width, height], low_size=[lw, lh]))
                print(f"{len(records)}/9 {row['episode_id']} {row['image_id']} | L={lw}x{lh} bytes={len(low)}")
            z.writestr('manifest.json', json.dumps(dict(repo=REPO, revision=REVISION, pillow_version=pillow_version,
                encoding='EXIF transpose, RGB, thumbnail 128x128 LANCZOS, JPEG quality 90',
                retrieval='pinned HF download' if download else 'local-only; original remote provenance not independently checked',
                prepared_hashes=plan['prepared_hashes'], review_sha256=plan['review_sha256'], images=records), indent=2)+'\n')
        with zipfile.ZipFile(temp_zip) as z:
            require(z.testzip() is None and len(z.namelist()) == 19, 'Archive integrity failure')
            for row in records:
                require(sha(z.read(row['original_archive_path'])) == row['original_sha256'], 'Original hash mismatch')
                require(sha(z.read(row['low_archive_path'])) == row['low_sha256'], 'Low hash mismatch')
        require(not output.exists(), 'Output appeared during export')
        temp_zip.replace(output)
    print(f'Saved: {output} | 9 original + 9 low images; no model calls')


def self_test():
    from PIL import Image
    assert safe_path('data/image/scenario/D3_IMG_001.png') == 'data/image/scenario/D3_IMG_001.png'
    for path in ['../image/s/x.jpg', 'data/image/../x.jpg', 'data/image/s/../../x.jpg', '/data/image/s/x.jpg', 'data/image/s/x.jpg?x', 'data/image/s/%2e%2e.jpg']:
        try:
            safe_path(path)
        except ValueError:
            pass
        else:
            raise AssertionError(f'Accepted unsafe path: {path}')
    buf = io.BytesIO()
    Image.new('RGB', (256, 128), 'blue').save(buf, format='PNG')
    low, size, low_size = encode(buf.getvalue())
    assert size == (256, 128) and low_size == (128, 64) and low[:2] == b'\xff\xd8'
    print('Self-test passed: safe path, image encoding.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', type=Path, default=Path('results/memgallery/prepared/train'))
    p.add_argument('--audit', type=Path, default=Path('results/memgallery/scope_audit/train'))
    p.add_argument('--data', type=Path, default=Path('data/memgallery'))
    p.add_argument('--output', type=Path, default=Path.home() / 'Downloads/bamo_memgallery_pilot_images.zip')
    p.add_argument('--plan', action='store_true')
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--local-only', action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    plan, rows = verify(args.prepared, args.audit)
    print(f'TRAIN PILOT | revision={REVISION} | episodes=3 images=9 | pending image review')
    if args.plan:
        for row in rows:
            print(row['source_path'])
        print('Plan verified; no downloads or inference.')
        return
    export(args.data, args.output, rows, plan, not args.local_only)


if __name__ == '__main__':
    main()
