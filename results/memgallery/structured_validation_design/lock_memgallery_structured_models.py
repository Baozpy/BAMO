"""Fit structured utility models on the five fixed training scenarios only."""
import argparse
import json
from pathlib import Path
import train_memgallery_structured_utility as train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in train.HASHES:
        p.add_argument('--' + key.replace('_', '-'), type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    rows, bank = train.load(args)
    train.check(len(rows) == 552 and len(bank) == 5, 'Training inventory changed')
    lock = dict(protocol='memgallery-structured-validation-v1', training_code_sha256=train.sha(Path(train.__file__).read_bytes()),
                training_input_hashes=train.HASHES, alpha=train.ALPHA, train_episodes=sorted(bank),
                training_cells=len(rows), training_allocations=sum(len(ep['meta']) for ep in bank.values()),
                primary_model='diagnostic_low_unary_high_lexical', primary_baseline='text_first_lexical_coverage',
                primary_metric='scenario macro mean byte-weighted regret on [0, full memory cost]',
                secondary_metrics=['all-budget nontrivial breakpoint regret', 'low-budget nontrivial breakpoint regret', 'low-byte-weighted regret', 'high-byte-weighted regret'],
                rule='Unary if budget < full text bytes; otherwise Lexical Coverage',
                models={name:{kind:train.model_fit(list(bank.values()), exclude, kind).tolist() for kind in train.LEARNED}
                        for name,exclude in [('all',False),('exclude_flagged',True)]})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(lock,indent=2,sort_keys=True)+'\n'
    if args.output.exists():
        train.check(args.output.read_text()==data,'Existing lock differs; do not overwrite')
    else: args.output.write_text(data)
    print('Locked five training scenarios; 552 rewards; no validation inputs or inference.')

if __name__=='__main__': main()
