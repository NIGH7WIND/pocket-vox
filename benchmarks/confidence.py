"""Offline comparison. Reads only synthetic data and talks to local Gemma."""
import csv
import math
import re
import sys
import time
import intent_bench as b


def expanded():
    with (b.ROOT/'intent_holdout.csv').open(encoding='utf8') as f:
        return list(b.CASES)+[(r['group'],r['question'],r['expected']=='search',r['history'])
                              for r in csv.DictReader(f)]


def decide(model, q, h, http, cfg, seed, use_fallback=True):
    text = q.lower().replace("’","'")
    combined = text+' '+h.lower()
    if re.search(r"\b(password|passphrase|private|secret|api key|access token|auth token|otp|pin code|recovery phrase|credit card|my (?:notes|email|address|files|clipboard|account|phone|inbox|calendar)|confidential|bearer)\b|@|\d{8,}",combined) or re.search(
            r"\b(?:offline|no (?:web|internet|search|browsing|online)|without (?:using|going|looking|searching|browsing)|(?:don't|do not|never|avoid|skip) (?:use|go|browse|search|check|look|google|the web)|only (?:use|from)|use (?:just|only)|from memory)\b",text):
        return 'guard',False,0,0
    if re.match(r'^(?:(?:please|uh|can you|could you) )*(?:search (?:online|the web|for)|google |check online|browse the web|look up |find me (?:a source|a link))',text):
        return 'explicit',True,0,0
    if re.match(r'^(?:translate|rewrite|summarize|calculate|draft|compose|tell me a joke|write a poem)\b',text):
        return 'task',False,0,0
    w,idf,bias=model
    score=bias+sum(w[k]*v for k,v in b.vector(b.features(q,h),idf).items())
    probability=1/(1+math.exp(-score))
    if not use_fallback:
        return 'guarded_cpu',probability>=.5,0,0
    if probability<=.35 or probability>=.75:
        return 'confident',probability>=.75,0,0
    result=b.generate(http,cfg,'json',q,h,seed)
    return ('invalid_local' if result['bad'] else 'fallback',
            result['attempted'] and not result['bad'],result['tokens'],result['generated'])


def run(method,model,http,cfg,item,seed):
    if method not in ('selective','guarded'):
        row=b.trial('cpu' if method=='expanded' else method,model,http,cfg,item,seed)
        return dict(row,method=method)
    q,h=item['question'],item['history']
    start=time.perf_counter()
    engine,search,tokens,out=decide(model,q,h,http,cfg,seed,method=='selective')
    ms=(time.perf_counter()-start)*1000
    answer=None
    if not search:
        a=b.generate(http,cfg,'answer',q,h,seed)
        if not a['bad']:
            answer=round(ms+a['ms'],3)
    return dict(seed=seed,method=method,engine=engine,predicted='search' if search else 'local',
                route_ms=round(ms,5),answer_ms=answer,input_tokens=tokens,output_tokens=out,**item)


if __name__=='__main__':
    method=sys.argv[1]
    assert method in ('cpu','expanded','selective','hybrid','token','guarded')
    b.main(method,'confidence',expanded() if method in ('expanded','selective','guarded') else b.CASES,
           run,('cpu','expanded','selective','guarded'))
