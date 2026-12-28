"""Text-only Qwen3.5-0.8B in MLX, FP32 evaluation with independent 128-token windows."""
from common import *
import mlx.core as mx
import mlx.nn as nn
sys.path.append(str(ROOT/'vendor'/'mlx_lm'))
from models.gated_delta import normalize_qk,gated_delta_update

def norm(x,w):
    return mx.fast.rms_norm(x,1+w,1e-6)
def layer(x,i,w,probe):
    batch,n,d=x.shape
    def W(k):return w['layers.'+str(i)+'.'+k]
    def lin(u,k):return u@W(k+'.weight').T
    u=norm(x,W('input_layernorm.weight'))
    probe(str(i)+'_att',u)
    if i%4!=3:
        s='linear_attn.'
        h=lin(u,s+'in_proj_qkv')
        a=lin(u,s+'in_proj_a')
        b=lin(u,s+'in_proj_b')
        z=lin(u,s+'in_proj_z').reshape(batch,n,16,128)
        h=mx.pad(h,[(0,0),(3,0),(0,0)])
        conv=W(s+'conv1d.weight')[:,0,:]
        h=nn.silu(sum(h[:,r:r+n,:]*conv[:,r] for r in range(4)))
        q,k,v=[t.reshape(batch,n,16,128).transpose(0,2,1,3) for t in mx.split(h,3,axis=-1)]
        q,k,v=[arr.transpose(0,2,1,3) for arr in (q,k,v)]
        q,k=normalize_qk(q,k,inv_scale=128**-.5,eps=1.e-6)
        y,_=gated_delta_update(q,k,v,a,b,W(s+'A_log'),W(s+'dt_bias'),None,None,use_kernel=True)
        y=mx.fast.rms_norm(y,W(s+'norm.weight'),1.e-6)*nn.silu(z)
        out=y.reshape(batch,n,2048)
        out_name=s+'out_proj'
    else:
        s='self_attn.'
        def rope(r):
            theta=mx.arange(n)[:,None]*(10000000.**(-mx.arange(32,dtype=mx.float32)/32))
            c=mx.cos(theta);sn=mx.sin(theta)
            lo=r[...,:32];hi=r[...,32:64]
            return mx.concatenate([lo*c-hi*sn,lo*sn+hi*c,r[...,64:]],axis=-1)
        q,gate=mx.split(lin(u,s+'q_proj').reshape(batch,n,8,512),2,axis=-1)
        k=lin(u,s+'k_proj').reshape(batch,n,2,256)
        v=lin(u,s+'v_proj').reshape(batch,n,2,256).transpose(0,2,1,3)
        q=rope(norm(q,W(s+'q_norm.weight')).transpose(0,2,1,3))
        k=rope(norm(k,W(s+'k_norm.weight')).transpose(0,2,1,3))
        y=mx.fast.scaled_dot_product_attention(q,k,v,scale=1/16,mask='causal')
        out=(y.transpose(0,2,1,3)*mx.sigmoid(gate)).reshape(batch,n,2048)
        out_name=s+'o_proj'
    probe(str(i)+'_out',out)
    x=x+lin(out,out_name)
    u=norm(x,W('post_attention_layernorm.weight'))
    probe(str(i)+'_mlp',u)
    v=nn.silu(lin(u,'mlp.gate_proj'))*lin(u,'mlp.up_proj')
    probe(str(i)+'_down',v)
    return x+lin(v,'mlp.down_proj')

def weights(mode):
    raw=tensors()
    if mode=='ref':
        return {k:mx.array(dense(w)) for k,w in raw.items()}
    from quant import reconstruct
    return {k:mx.array(arr) for k,arr in reconstruct(mode,raw)}

def hidden(seq,w,collect=False):
    x=w['embed_tokens.weight'][mx.array(seq)]
    def probe(name,u):
        if not collect:return
        z=u.reshape(-1,u.shape[-1])
        g=(z.T@z)/len(z)
        a=np.asarray(g)
        assert np.isfinite(a).all()
        np.save(TEMP/(name+'.npy'),a)
    for i in range(24):
        x=layer(x,i,w,probe)
        mx.eval(x)
    x=norm(x,w['norm.weight'])
    probe('head',x)
    return x
def score(seq,w):
    x=hidden(seq[:,:-1],w)
    y=mx.array(seq[:,1:].reshape(-1))
    v=x.reshape(-1,1024)
    h=w['embed_tokens.weight']
    stats=[]
    for i in range(0,len(v),256):
        z=v[i:i+256]@h.T
        labels=y[i:i+256]
        nll=mx.logsumexp(z,axis=-1)-mx.take_along_axis(z,labels[:,None],axis=-1)[:,0]
        right=(mx.argmax(z,axis=-1)==labels)
        stats.append(np.stack([np.asarray(nll),np.asarray(right).astype('f4')],axis=-1))
    return np.concatenate(stats).reshape(len(seq),-1,2).sum(axis=1,dtype='f8')

def run(mode,sets):
    t=time.perf_counter()
    w=weights(mode)
    mx.eval(*w.values())
    print('loaded',mode,round(time.perf_counter()-t,2),flush=True)
    tok=np.load(TEMP/'tokens.npz')
    for s in sets:
        if s=='cal':
            assert mode=='ref'
            hidden(tok[s][:,:-1],w,True)
            print('calibration done',round(time.perf_counter()-t,2),flush=True)
            continue
        x=tok[s]
        scores=np.concatenate([score(x[i:i+32],w) for i in range(0,len(x),32)])
        assert np.isfinite(scores).all()
        out=dict(mode=mode,split=s,loss=scores[:,0].tolist(),hits=scores[:,1].astype(int).tolist(),
                 count=128*len(scores),ppl=float(np.exp(scores[:,0].mean()/128)),acc=float(scores[:,1].mean()/128*100))
        (OUT/f'{mode}-{s}.json').write_text(json.dumps(out))
        print(mode,s,round(out['ppl'],4),round(out['acc'],3),round(time.perf_counter()-t,1),flush=True)
    if mode=='ref':
        from tokenizers import Tokenizer
        tok=Tokenizer.from_file(str(ROOT/'tokenizer.json'))
        if hasattr(tok,'compile'):tok=tok.compile()
        ids=tok.encode('The capital of France is',add_special_tokens=False).ids
        x=hidden(np.array([ids],'i4'),w)
        logits=np.asarray(x[0,-1]@w['embed_tokens.weight'].T)
        top=logits.argsort()[-5:][::-1].tolist()
        print('top',top,[tok.decode([j]) for j in top],flush=True)
        np.save(TEMP/'check.npy',logits)
if __name__=='__main__':
    for m in sys.argv[1].split(','):run(m,sys.argv[2:])

