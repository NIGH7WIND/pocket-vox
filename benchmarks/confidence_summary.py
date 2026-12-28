"""Validate paired runs and summarize measured decision and memory costs."""
import csv
import json
from collections import Counter
from intent_summary import ROOT, stats


def read(name):
    with (ROOT/f'confidence_{name}.csv').open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def report(method):
    items = read('holdout')
    rows = read(method)
    assert Counter((r['seed'],r['id']) for r in rows)==Counter(
        (seed,item['id']) for seed in ['17','83'] for item in items)
    assert all(all(row[k]==v for k,v in items[int(row['id'])].items()) for row in rows)
    data = stats(rows)
    memory = json.loads((ROOT/f'confidence_{method}.json').read_text())
    data.update(peak=memory['peak'][2:],delta=round(memory['peak'][2]-memory['base'][2],2),
                changed=sum(len({r['predicted'] for r in rows if r['id']==i['id']})>1 for i in items))
    times=sorted(float(r['route_ms']) for r in rows)
    data['p95']=times[-len(times)//20]
    print(method,data)
    if method=='selective':
        for engine in sorted({r['engine'] for r in rows}):
            subset=[r for r in rows if r['engine']==engine]
            print(engine,len(subset),stats(subset)['correct'],stats(subset)['route'])
        print(Counter((r['id'],r['question']) for r in rows if r['expected']!=r['predicted']))


if __name__=='__main__':
    for method in ('selective','expanded','cpu','token','hybrid','guarded'):
        if (ROOT/f'confidence_{method}.json').exists():
            report(method)
