"""Fixed follow-up on disjoint validation windows at 512 targets per context on the WikiText-2 validation file."""
from evaluate import *
from tokenizers import Tokenizer
def main():
    tok=Tokenizer.from_file(str(ROOT/'tokenizer.json'))
    if hasattr(tok,'compile'):tok=tok.compile()
    ids=tok.encode((ROOT/'wiki_valid.txt').read_text(),add_special_tokens=False).ids
    z=np.array(ids[:len(ids)//513*513],dtype='i4').reshape(-1,513)
    rows=np.random.default_rng(20261230).permutation(len(z))[128:256]
    assert set(rows).isdisjoint(json.loads((OUT/'longsplit.json').read_text())['rows'])
    x=z[rows]
    assert len(set(rows))==128
    (OUT/'followupsplit.json').write_text(json.dumps(dict(rows=rows.tolist(),digest=hashlib.sha256(x.tobytes()).hexdigest())))
    for m in 'constant,gg-q3_K-reg,scale,ridge,mlx-4-64'.split(','):
        t=time.perf_counter()
        w=weights(m)
        mx.eval(*w.values())
        scores=np.concatenate([score(x[i:i+8],w) for i in range(0,len(x),8)])
        assert np.isfinite(scores).all()
        out=dict(mode=m,split='followup',loss=scores[:,0].tolist(),hits=scores[:,1].astype(int).tolist(),
                 count=512*len(scores),ppl=float(np.exp(scores[:,0].mean()/512)),acc=float(scores[:,1].mean()/512*100))
        (OUT/f'{m}-followup.json').write_text(json.dumps(out))
        print(m,round(out['ppl'],4),round(out['acc'],3),round(time.perf_counter()-t,1),flush=True)
        del w
if __name__=='__main__':main()

