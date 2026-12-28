"""Check per-position reference logits at 512-token length on the validation file."""
from crosscheck import *
from tokenizers import Tokenizer
def main():
    m=Model(ModelArgs.from_dict(json.loads((ROOT/'config.json').read_text())))
    w=weights('ref')
    m.load_weights(list(m.sanitize({PFX+k:v for k,v in w.items()}).items()),strict=True)
    m.eval()
    tok=Tokenizer.from_file(str(ROOT/'tokenizer.json'))
    if hasattr(tok,'compile'):tok=tok.compile()
    ids=tok.encode((ROOT/'wiki_valid.txt').read_text(),add_special_tokens=False).ids
    seq=np.array([ids[:512]],'i4')
    ref=m(mx.array(seq))[0]
    alt=hidden(seq,w)[0]@w['embed_tokens.weight'].T
    diff=abs(alt-ref)
    result=dict(count=len(seq[0]),max_error=float(diff.max()),mean_error=float(diff.mean()),
                top1_matches=int(mx.sum(alt.argmax(axis=-1)==ref.argmax(axis=-1))))
    print(result,flush=True)
    (OUT/'crosslong.json').write_text(json.dumps(result))
    assert result['top1_matches']>=511 and result['mean_error']<.01
if __name__=='__main__':main()

