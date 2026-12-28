"""Summarize completed routing experiments. No inference or network access."""
import csv
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent


def read(suite):
    with (ROOT / f'routing_{suite}.csv').open(encoding='utf8') as f:
        for row in csv.DictReader(f):
            for key in ('search','expected','match','attempted','bad','mixed'):
                row[key] = row.get(key) == 'True'
            for key in ('ms','ready','tokens','total','fresh','generated'):
                row[key] = float(row[key])
            yield row


def summarize(rows):
    yes = [r for r in rows if r['expected']]
    no = [r for r in rows if not r['expected']]
    tp = [r for r in yes if r['search']]
    tn = [r for r in no if not r['search'] and not r['bad']]
    fp = sum(r['attempted'] for r in no)
    def mid(group, key):
        return round(median(r[key] for r in group), 2) if group else None
    def tail(group):
        return round(sorted(r['ready'] for r in group)[math.ceil(.9 * len(group))-1], 2) if group else None
    routes = {r['case']: r['search'] for r in rows if r['seed']=='17'}
    return dict(n=len(rows), correct=len(tp)+len(tn), false_positive=fp, missed=len(yes)-len(tp),
                subject=sum(r['match'] for r in tp), invalid=sum(r['bad'] for r in rows),
                mixed=sum(r['mixed'] for r in rows), changed=sum(r['search']!=routes.get(r['case'])
                    for r in rows if r['seed']=='83'), rule=sum(r['engine']=='rule' for r in rows),
                route_ms=mid(rows,'ms'), local_ms=mid(tn,'ready'), search_ms=mid(tp,'ready'),
                input_tokens=mid(rows,'tokens'), local_total=mid(tn,'total'),
                search_input=mid(tp,'total'), local_fresh=mid(tn,'fresh'),
                search_output=mid(tp,'generated'), local_p90=tail(tn), search_p90=tail(tp),
                fallback_ms=mid([r for r in rows if r['engine']=='json'],'ms'),
                local_routed=mid([r for r in tn if r['engine']=='json'],'ready'),
                search_routed=mid([r for r in tp if r['engine']=='json'],'ready'))


if __name__ == '__main__':
    for suite in ['main','stress','combined','strict','conservative']:
        files = ('main', 'stress') if suite == 'combined' else (suite,)
        if not all((ROOT / f'routing_{s}.csv').exists() for s in files):
            continue
        data = [row for s in files for row in read(s)]
        for method in dict.fromkeys(r['method'] for r in data):
            rows = [r for r in data if r['method']==method]
            print(suite,method,summarize(rows))
