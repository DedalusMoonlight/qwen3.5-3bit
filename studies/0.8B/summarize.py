"""Reproduce the scores and paired comparisons using only Python, NumPy and the saved JSON."""
from pathlib import Path
import csv, json
import numpy as np
root=Path(__file__).resolve().parent/'results'
def read(key):return json.loads((root/(key+'.json')).read_text())
modes='ref,gg-q3_K-im,gg-iq3_s-im,gg-q3_K-fb,gg-iq3_s-fb,mlx-3-64,mlx-4-64,gg-q4_K-im,walsh,scale,ridge,ridge0,constant,stripe,gg-q3_K,gg-q3_K-reg,gg-iq3_s-reg,gg-q4_K-reg'.split(',')
sets={'dev':['dev'],'AB':['wikiA','wikiB'],'stories':['stories'],'CD':['wikiC','wikiD'],'C':['wikiC'],'D':['wikiD']}
def save(name,rows):
    with (root/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    idx=read('splits')
    seen=set()
    for rows in idx['wiki'].values():
        assert not seen.intersection(rows) and len(rows)==len(set(rows))
        assert np.all(np.diff(np.array(rows).reshape(-1,4),axis=1)==1)
        seen.update(rows)
    assert len(set(idx['stories']))==64
    summary=[];paired=[]
    for group,names in sets.items():
        scores={}
        for m in modes:
            data=[read(m+'-'+s) for s in names]
            for z,s in zip(data,names):
                assert z['count']==128*len(z['loss']) and len(z['hits'])==len(z['loss'])
                assert z['mode']==m and z['split']==s
                assert abs(np.exp(sum(z['loss'])/z['count'])-z['ppl'])<1e-8
                assert abs(sum(z['hits'])/z['count']*100-z['acc'])<1e-8
            loss=np.concatenate([z['loss'] for z in data])/128
            hits=np.concatenate([z['hits'] for z in data])/128
            unit=1 if group=='stories' else 4
            scores[m]=loss.reshape(-1,unit).mean(axis=1)
            if m=='ref':n=1504791232
            else:
                meta=read(m)
                n=meta['bytes']
                assert n==sum(z[-1] for z in meta['layout'])
                assert sum(int(np.prod(z[2])) for z in meta['layout'])==752393024
            summary.append(dict(group=group,mode=m,targets=len(loss)*128,units=len(scores[m]),payload_bytes=n,
                 bits_per_text_parameter=8*n/752393024,nll=loss.mean(),ppl=np.exp(loss.mean()),top1_pct=100*hits.mean()))
        units=len(scores['ridge'])
        sample=np.random.default_rng(20261229).integers(units,size=(10000,units))
        for m in modes:
            dif=scores['ridge']-scores[m]
            pct=np.expm1(dif.mean())*100
            lo,hi=np.percentile(np.expm1(dif[sample].mean(axis=1))*100,[2.5,97.5])
            paired.append(dict(group=group,candidate='ridge',comparison=m,pct=pct,lo=lo,hi=hi,
                               wins=int((dif<0).sum()),n=units))
            if group=='CD':
                print(f"{m:17s} {np.exp(scores[m].mean()):7.3f} {summary[-len(modes)+modes.index(m)]['top1_pct']:7.3f} {pct:+7.2f} [{lo:+6.2f}, {hi:+6.2f}] {sum(dif<0)}/{units}")
    if (root/'longsplit.json').exists():
        assert len(set(read('longsplit')['rows']))==128
        sample=np.random.default_rng(20261231).integers(128,size=(10000,128))
        for m in 'ref,ridge,gg-q3_K-reg,gg-iq3_s-reg,mlx-4-64,gg-q4_K-reg,ridge0,constant,gg-iq3_s-im,gg-q3_K-im,gg-q4_K-im'.split(','):
            z=read(m+'-valid512')
            assert z['count']==65536 and len(z['hits'])==len(z['loss'])==128
            loss=np.array(z['loss'])/512
            assert abs(np.exp(loss.mean())-z['ppl'])<1e-8
            assert abs(sum(z['hits'])/65536*100-z['acc'])<1e-8
            n=1504791232 if m=='ref' else read(m)['bytes']
            summary.append(dict(group='valid512',mode=m,targets=65536,units=128,payload_bytes=n,
                 bits_per_text_parameter=8*n/752393024,nll=loss.mean(),ppl=np.exp(loss.mean()),top1_pct=z['acc']))
            dif=np.array(read('ridge-valid512')['loss'])/512-loss
            pct=np.expm1(dif.mean())*100
            lo,hi=np.percentile(np.expm1(dif[sample].mean(axis=1))*100,[2.5,97.5])
            paired.append(dict(group='valid512',candidate='ridge',comparison=m,pct=pct,lo=lo,hi=hi,
                               wins=int((dif<0).sum()),n=128))
            print(f"{m:17s} {z['ppl']:7.3f} {z['acc']:7.3f} {pct:+7.2f} [{lo:+6.2f}, {hi:+6.2f}] {sum(dif<0)}/128")
    if (root/'followupsplit.json').exists():
        rows=set(read('followupsplit')['rows'])
        assert len(rows)==128 and rows.isdisjoint(read('longsplit')['rows'])
        sample=np.random.default_rng(20270101).integers(128,size=(10000,128))
        for m in 'constant,gg-q3_K-reg,scale,ridge,mlx-4-64'.split(','):
            z=read(m+'-followup')
            assert z['count']==65536 and len(z['hits'])==len(z['loss'])==128
            loss=np.array(z['loss'])/512
            assert abs(np.exp(loss.mean())-z['ppl'])<1e-8
            assert abs(sum(z['hits'])/65536*100-z['acc'])<1e-8
            n=read(m)['bytes']
            summary.append(dict(group='followup',mode=m,targets=65536,units=128,payload_bytes=n,
                 bits_per_text_parameter=8*n/752393024,nll=loss.mean(),ppl=np.exp(loss.mean()),top1_pct=z['acc']))
            dif=np.array(read('constant-followup')['loss'])/512-loss
            pct=np.expm1(dif.mean())*100
            lo,hi=np.percentile(np.expm1(dif[sample].mean(axis=1))*100,[2.5,97.5])
            paired.append(dict(group='followup',candidate='constant',comparison=m,pct=pct,lo=lo,hi=hi,
                               wins=int((dif<0).sum()),n=128))
            print(f"{m:17s} {z['ppl']:7.3f} {z['acc']:7.3f} {pct:+7.2f} [{lo:+6.2f}, {hi:+6.2f}] {sum(dif<0)}/128")
    save('aggregate.csv',summary)
    save('paired.csv',paired)
if __name__=='__main__':main()

