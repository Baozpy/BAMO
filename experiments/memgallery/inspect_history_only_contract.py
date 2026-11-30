#!/usr/bin/env python3
"""Read-only development schema audit; no model calls or test archive access."""
import argparse
import ast
import csv
import io
import json
import re
import zipfile
from pathlib import Path

TRAIN_SCENARIO = 'Architecture_Art_Culture_Exhibition_Technology'
TRAIN_EPISODE = TRAIN_SCENARIO + '::D8'
SOURCE_FILES = (
    'experiments/real/prepare_memgallery_observations.py',
    'experiments/real/prepare_memgallery_observations_v1.py',
    'experiments/real/build_memgallery_structured_pilot.py',
    'experiments/real/build_memgallery_structured_text_expansion.py',
    'experiments/real/build_memgallery_structured_validation.py',
    'experiments/real/download_memgallery_pilot_images.py',
)
RELEVANT = re.compile(r'load|history|dialog|turn|episode|observation|alloc|render|image|text|mask|budget|cost|byte|query|score|reward|answer|prompt|baseline|main|select|build|prepare|infer|call|predict|generate|request|model|client|encode|message|parse|extract|judge|evidence|pack|compress|context', re.I)


def clean_source(s):
    # Redact common literal credential formats before writing a shareable report.
    s = re.sub(r'\b(?:sk-[A-Za-z0-9_-]{12,}|hf_[A-Za-z0-9]{12,})\b', '[REDACTED]', s)
    s = re.sub(r'''(?im)^([^\n]*(?:api[_-]?key|access[_-]?token|password|secret)\s*[:=]\s*)(["'])([^\n]*?)\2''', r'\1"[REDACTED_LITERAL]"', s)
    return s


def shape(obj, depth=0):
    if depth >= 7:
        return {'type': type(obj).__name__}
    if isinstance(obj, dict):
        keys = list(obj)
        fields = {}
        for k in keys[:24]:
            name = k if re.fullmatch(r'[A-Za-z0-9_.:-]{1,80}', str(k)) else '<dynamic-key>'
            if name in fields:
                continue
            fields[name] = shape(obj[k], depth+1)
        return {'type': 'dict', 'size': len(keys), 'fields': fields}
    if isinstance(obj, list):
        return {'type': 'list', 'size': len(obj), 'examples': [shape(v, depth+1) for v in obj[:2]]}
    return {'type': type(obj).__name__}


def source_report(path):
    if not path.is_file():
        return 'NOT FOUND\n'
    src = path.read_text(encoding='utf-8')
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return f'AST parse failed: {exc}\n'
    lines = src.splitlines()
    parts = ['Functions / classes:']
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            parts.append(f'{node.lineno}-{node.end_lineno}: {node.name}')
    parts.append('\nSelected source (imports, module constants, relevant top-level definitions):')
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign)):
            include = True
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            include = bool(RELEVANT.search(node.name))
        else:
            include = False
        if include:
            start = min([node.lineno] + [d.lineno for d in getattr(node, 'decorator_list', [])])
            parts.append(f'\n# Original lines {start}-{node.end_lineno}\n' + '\n'.join(lines[start-1:node.end_lineno]))
    return clean_source('\n'.join(parts))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--train-audit', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.train_audit.name != 'bamo_step26c4_structured_utility.zip':
        raise ValueError('Only the explicitly named training audit is allowed')
    root = args.root.resolve()
    sections = []
    def add(title, body):
        sections.append('\n' + '='*80 + '\n' + title + '\n' + '='*80 + '\n' + body)
    raw = root / 'data/memgallery/data/dialog' / (TRAIN_SCENARIO + '.json')
    if raw.is_file():
        data = json.loads(raw.read_text(encoding='utf-8'))
        add('TRAIN RAW JSON STRUCTURE (types and field names, no scalar values)', json.dumps(shape(data), indent=2, ensure_ascii=False))
    else:
        add('TRAIN RAW JSON STRUCTURE', 'NOT FOUND: ' + str(raw))
    with zipfile.ZipFile(args.train_audit) as z:
        member = 'results/scored_predictions.csv'
        with z.open(member) as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding='utf-8-sig', newline=''))
            headers = reader.fieldnames
            allocs = set()
            for row in reader:
                if row['episode_id'] == TRAIN_EPISODE:
                    allocs.add((row['allocation'], int(row['memory_bytes'])))
        add('TRAIN AUDIT CONTRACT (allocation IDs and byte costs only; no rewards or query values)', json.dumps({'columns': headers, 'episode': TRAIN_EPISODE, 'allocations': sorted(allocs, key=lambda x:(x[1],x[0]))}, indent=2))
    for name in SOURCE_FILES:
        add(name, source_report(root / name))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        f.write('\n'.join(sections) + '\n')
    print('Train schema and source contract audit complete.')
    print('Validation/test data not loaded; no new model calls.')
    print('Saved:', args.output)
    print('Review report for any private literals before sharing.')


if __name__ == '__main__':
    main()
