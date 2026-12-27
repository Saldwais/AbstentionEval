"""Pair score records from original and reversed option orders."""
import argparse,csv,json,math
from pathlib import Path
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('original',type=Path);parser.add_argument('reversed',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args()
    first={r['id']:r for r in map(json.loads,args.original.read_text().splitlines())}
    second={r['id']:r for r in map(json.loads,args.reversed.read_text().splitlines())}
    assert set(first)==set(second) and len(first)==120
    args.output.mkdir(exist_ok=False)
    out={'tune':[],'holdout':[]}; stats={}
    for k,p in first.items():
        q=second[k]
        assert p['split']==q['split'] and p['correct_label']!=q['correct_label']
        stats.setdefault(p['split'], {'total':0,'pair_valid':0,'flipped':0,'both_correct':0,'picks_a_original':0,'picks_a_reversed':0})
        s=stats[p['split']]; s['total']+=1
        # Only complete valid pairs can enter exploratory ensemble; report exclusions.
        if 'error' in p or 'error' in q: continue
        s['pair_valid']+=1; s['flipped']+=int(p['correct']!=q['correct'])
        s['both_correct']+=int(p['correct'] and q['correct'])
        s['picks_a_original']+=int(p['chosen']=='A');s['picks_a_reversed']+=int(q['chosen']=='A')
        pa=(math.exp(p['logprob_a'])/p['sum_prob']+math.exp(q['logprob_b'])/q['sum_prob'])/2
        chosen='A' if pa>=.5 else 'B'; confidence=max(pa,1-pa)
        out[p['split']].append((k,confidence,int(chosen==p['correct_label'])))
    for split,rows in out.items():
        with (args.output/(split+'.csv')).open('x',newline='') as f:
            w=csv.writer(f);w.writerow(['id','confidence','correct']);w.writerows(rows)
    print(json.dumps(stats,indent=2))
if __name__=='__main__':main()
