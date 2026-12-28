"""Summarize benchmark CSVs without reloading any models."""
import csv
import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent


def stats(rows):
    searches = [r for r in rows if r['expected']=='search']
    local = [r for r in rows if r['expected']=='local']
    tp = [r for r in searches if r['predicted']=='search']
    tn = [r for r in local if r['predicted']=='local']
    fp = [r for r in local if r['predicted']=='search']
    invalid = [r for r in rows if r['predicted']=='invalid']
    def timing(items, key='route_ms'):
        values = sorted(float(r[key]) for r in items if r[key]!='')
        if not values:
            return None
        return [round(median(values),4),round(values[ceil(len(values)*.9)-1],4)]
    return dict(correct=len(tp)+len(tn), n=len(rows), fp=len(fp), missed=len(searches)-len(tp),
                invalid=len(invalid), recall=len(tp)/len(searches) if searches else None,
                restricted_fp=sum(r['group']=='restricted' for r in fp),
                route=timing(rows), answer=timing(tn,'answer_ms'), search=timing(tp),
                input_tokens=timing(rows,'input_tokens'), output_tokens=timing(rows,'output_tokens'))


def summarize(method):
    with (ROOT/f'intent_{method}.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==len({(r['seed'],r['id']) for r in rows})==160
    assert Counter(r['expected'] for r in rows)=={'local':80,'search':80}
    if method=='token':
        assert all(r['output_tokens']=='1' for r in rows)
    changes = sum(len({r['predicted'] for r in rows if int(r['id'])==i})>1 for i in range(80))
    memory = json.loads((ROOT/f'intent_{method}.json').read_text())
    return dict(**stats(rows),changed=changes,peak_mib=memory['peak'],base_mib=memory['base'],
                groups={k:stats([r for r in rows if r['group']==k]) for k in sorted({r['group'] for r in rows})},
                engines={k:stats([r for r in rows if r['engine']==k]) for k in sorted({r['engine'] for r in rows})})


if __name__=='__main__':
    for method in ['cpu','token','hybrid']:
        if not (ROOT/f'intent_{method}.json').exists():
            continue
        report = summarize(method)
        print(method,{k:v for k,v in report.items() if k not in ('groups','engines')})
        print({k:v['correct'] for k,v in report['groups'].items()})
        if method=='hybrid':
            print(report['engines'])
