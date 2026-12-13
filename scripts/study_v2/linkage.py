"""Stream exact and perceptual matches, distinguishing partition roles and evidence."""
from collections import Counter, defaultdict
import gzip
import itertools
import numpy as np
from PIL import Image
from common import *
from research_manifest import sources


def relation(a,b):
    if a==b:
        return 'within '+a
    if 'test' in a and 'test' in b:
        return 'two historical tests'
    if 'test' in a or 'test' in b:
        return 'development/test'
    return 'development/development'


def audit(task):
    out=run(task)
    rows=sources(task)
    active=[r for r in rows if 'excluded' not in r['split']]
    values=np.array([int(r['dhash'],16) for r in active],dtype=np.uint64)
    ids=[token(r['image_path']) for r in active]
    counts=Counter()
    oct_pairs=[]
    chest_overlap=set()
    cross_links=[]
    for field in ['participant_id','lesion_id','group_id','sha256','pixel_sha256']:
        splits=defaultdict(set)
        for r in active:
            if r.get(field):
                splits[r[field]].add(r['split'])
        for key,parts in splits.items():
            if len(parts)>1:
                cross_links.append(dict(field=field,key=token(key),splits='|'.join(sorted(parts))))
    csv_out(out/'shared-identifiers.csv',cross_links)
    with gzip.open(out/'similarity-ledger.csv.gz','wt',encoding='utf8',newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow(['a','b','split_a','split_b','relation','distance','identity_evidence','disposition'])
        for i,r in enumerate(active):
            distances=np.bitwise_count(values[:i]^values[i])
            for j in np.flatnonzero(distances<=4):
                s=active[j]
                a,b=r['split'],s['split']
                if a.startswith('previous_') and b.startswith('previous_'):
                    continue
                where=relation(a,b)
                evidence=('same file' if r['sha256']==s['sha256'] else 'same decoded pixels' if r['pixel_sha256']==s['pixel_sha256']
                    else 'linked group' if r['group_id']==s['group_id'] else 'dHash only')
                decision={'dHash only':'unresolved capture identity','linked group':'documented group; separate rasters'}.get(evidence,'confirmed exact match')
                writer.writerow([ids[i],ids[j],a,b,where,int(distances[j]),evidence,decision])
                counts[where,evidence]+=1
                if task=='pneumonia' and where=='two historical tests' and r['pixel_sha256']==s['pixel_sha256']:
                    chest_overlap.add(r['pixel_sha256'])
                if task=='oct' and where=='development/test':
                    pics=[]
                    for v in (r,s):
                        with Image.open(ROOT/v['image_path']) as im:
                            pics.append(np.asarray(im.convert('L').resize((128,128)),float))
                    oct_pairs.append(dict(a=ids[i],b=ids[j],distance=int(distances[j]),class_a=r['class'],class_b=s['class'],
                        participant_match=r['participant_id']==s['participant_id'],correlation=float(np.corrcoef(pics[0].ravel(),pics[1].ravel())[0,1]),
                        mad=float(abs(pics[0]-pics[1]).mean()),disposition=decision))
    if task=='oct':
        old=read(V1/'oct_test_similarity.json')
        expected={frozenset((token(r['provider_test']),token(r['development']))) for r in old}
        assert {frozenset((r['a'],r['b'])) for r in oct_pairs}==expected
        csv_out(out/'development-test-adjudication.csv',oct_pairs)
    if task=='pneumonia':
        assert len(chest_overlap)==554
    write_json(out/'linkage.json',dict(exclusions=Counter(r['exclusion_reason'] for r in rows if r.get('exclusion_reason')),
        partitions=Counter(r['split'] for r in rows),pairs={' / '.join(k):v for k,v in counts.items()},
        group_type=sorted({r['group_type'] for r in active}),previous_test_shared_decoded_hashes=len(chest_overlap) if task=='pneumonia' else None,
        missing_participant=sum(not r['participant_id'] for r in active),
        note='A negative image screen cannot establish source or participant independence. Capture logs unavailable for ambiguous near matches.'))
    print(task,'linked',flush=True)

if __name__=='__main__':
    for task in TASKS:
        audit(task)
