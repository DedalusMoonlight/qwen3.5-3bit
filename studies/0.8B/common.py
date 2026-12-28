from pathlib import Path
import json,sys,os,time,hashlib
ROOT=Path(__file__).parent.resolve()
sys.path.insert(0,str(ROOT/'vendor'))
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','2')
import numpy as np
DATA=ROOT/'data'
OUT=ROOT/'results'
TEMP=ROOT/'temp'
for d in [OUT,TEMP]:d.mkdir(exist_ok=True)
PFX='model.language_model.'
def tensors():
    path=ROOT/'model.safetensors'
    with path.open('rb') as f:
        n=int.from_bytes(f.read(8),'little')
        h=json.loads(f.read(n))
    w={}
    for k,item in h.items():
        if not k.startswith(PFX): continue
        a,b=item['data_offsets']
        dtype={'F32':'<f4','BF16':'<u2'}[item['dtype']]
        w[k[len(PFX):]]=np.memmap(path,dtype,mode='r',offset=8+n+a,shape=tuple(item['shape']))
        assert w[k[len(PFX):]].nbytes==b-a
    return w

def dense(arr):
    return (arr.astype('u4')<<16).view('f4') if arr.dtype==np.uint16 else np.asarray(arr,'f4')
def large(w):
    return w.ndim==2 and min(w.shape)>=256
def label(name):
    if name.startswith('embed'): return 'head'
    layer=name.split('.')[1]
    sub=name.split('.')[-2]
    suffix={'down_proj':'down','gate_proj':'mlp','up_proj':'mlp','out_proj':'out','o_proj':'out'}.get(sub,'att')
    return layer+'_'+suffix
def make_inputs():
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(ROOT/'tokenizer.json'))
    if hasattr(tok,'compile'):tok=tok.compile()
    ids=tok.encode((DATA/'wiki.txt').read_text(),add_special_tokens=False).ids
    z=np.array(ids[:len(ids)//129*129],dtype='i4').reshape(-1,129)
    rng=np.random.default_rng(20261228)
    picks=rng.permutation(len(z)//4)
    d={}
    spans={}
    for name,i,j in [('cal',0,8),('dev',8,12),('wikiA',12,28),('wikiB',28,44),('wikiC',44,60),('wikiD',60,76)]:
        rows=(picks[i:j,None]*4+np.arange(4)).ravel()
        d[name]=z[rows]; spans[name]=rows.tolist()
    parts=(DATA/'valid.txt').read_text().split('<|endoftext|>')[1:-1]
    valid=[]; storyids=[]
    for i in range(3600,len(parts)):
        vals=tok.encode(parts[i].strip(),add_special_tokens=False).ids
        if len(vals)>=129:
            valid.append(vals[:129]);storyids.append(i)
        if len(valid)==64:break
    d['stories']=np.array(valid,'i4')
    assert len(valid)==64 and len(set(sum(spans.values(),[])))==304
    (OUT/'splits.json').write_text(json.dumps(dict(wiki=spans,stories=storyids,digests={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in d.items()})))
    np.savez(TEMP/'tokens.npz',**d)
    print('Tokens',[(k,v.shape) for k,v in d.items()])
if __name__=='__main__':
    w=tensors()
    print(len(w),sum(x.size for x in w.values()),sum(x.size for x in w.values() if large(x)),sum(x.nbytes for x in w.values() if not large(x)))
    make_inputs()

