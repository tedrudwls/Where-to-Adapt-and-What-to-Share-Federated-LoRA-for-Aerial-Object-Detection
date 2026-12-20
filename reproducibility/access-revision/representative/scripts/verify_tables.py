"""Rebuild the 14 AOD-4 table rows from per-client test scores (standard library)."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def calculate(root):
    groups = defaultdict(dict)
    records = json.loads((root / 'results/test84_by_client.json').read_text())
    for r in records:
        key = (r['condition'], r['study'], r['method'])
        pair = (r['partition_seed'], r['training_seed'])
        if pair in groups[key]:
            raise ValueError('Duplicate seed pair: %s' % (pair,))
        row = {'cumulative_model_state_MB_decimal': r['training_model_state_bytes'] / 1e6}
        for split in ('local', 'common'):
            scores = r[split]
            if [s['client_id'] for s in scores] != [0, 1, 2]:
                raise ValueError('Expected ordered scores from three clients')
            for metric in ('AP', 'AP50', 'AP75'):
                values = [s[metric] for s in scores]
                if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
                    raise ValueError('Invalid client score: ' + r['exp_name'])
                row[split + '_' + metric + '_pct'] = 100 * statistics.mean(values)
            if split == 'local':
                row['worst_client_AP_pct'] = 100 * min(s['AP'] for s in scores)
        groups[key][pair] = row
    with (root / 'results/accepted_summary.csv').open(newline='') as f:
        supplied = list(csv.DictReader(f))
    expected_pairs = {(p, t) for p in (42, 43, 44) for t in (1042, 1043)}
    expected_groups = {(r['condition'], r['study'], r['method']) for r in supplied}
    if len(records) != 84 or len(supplied) != 14 or set(groups) != expected_groups or len(groups) != 14:
        raise ValueError('Unexpected study coverage')
    recomputed = []
    for source in supplied:
        records = groups[(source['condition'], source['study'], source['method'])]
        if set(records) != expected_pairs:
            raise ValueError('Missing crossed seed')
        row = dict(source)
        for metric in next(iter(records.values())):
            values = [x[metric] for x in records.values()]
            for suffix, value in [('mean', statistics.mean(values)), ('sample_sd', statistics.stdev(values))]:
                col = metric + '_' + suffix
                if not math.isclose(float(source[col]), value, rel_tol=0, abs_tol=1e-10):
                    raise ValueError('Table mismatch: ' + col)
                row[col] = value
        recomputed.append(row)
    return recomputed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='optional new output CSV')
    args = parser.parse_args()
    rows = calculate(Path(__file__).resolve().parents[1])
    if args.output:
        with args.output.open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print('[PASS] Reproduced 14 condition/method rows from 84 runs and three client models per run.')
