"""Cross-check full-length logits against Apple's independent MLX-LM forward pass."""
from evaluate import *
sys.path.append(str(ROOT/'vendor'/'mlx_lm'))
from models.qwen3_5 import Model,ModelArgs
def main():
    m=Model(ModelArgs.from_dict(json.loads((ROOT/'config.json').read_text())))
    w=weights('ref')
    params=m.sanitize({PFX+k:v for k,v in w.items()})
    m.load_weights(list(params.items()),strict=True)
    m.eval()
    seq=np.load(TEMP/'tokens.npz')['dev'][:1,:128]
    ref=m(mx.array(seq))[0]
    alt=hidden(seq,w)[0]@w['embed_tokens.weight'].T
    diff=abs(alt-ref)
    result=dict(count=len(seq[0]),max_error=float(diff.max()),mean_error=float(diff.mean()),
                top1_matches=int(mx.sum(alt.argmax(axis=-1)==ref.argmax(axis=-1))))
    print(result,flush=True)
    (OUT/'crosscheck.json').write_text(json.dumps(result))
    assert result['top1_matches']>=127 and result['mean_error']<.01
if __name__=='__main__':main()
