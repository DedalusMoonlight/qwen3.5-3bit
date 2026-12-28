from common import *
import ctypes as C
from functools import lru_cache
from quant import ptr

@lru_cache(None)
def kernel():
    k=C.CDLL(str(ROOT/'libs7.so'))
    k.s7_encode.argtypes=[C.c_void_p]*6+[C.c_int]*3
    k.s7_read.argtypes=[C.c_void_p]*4+[C.c_int]
    k.s7_encode.restype=k.s7_read.restype=None
    return k

def center(name):
    if name.startswith('embed'):return 50
    if name.endswith(('down_proj.weight','up_proj.weight')):return 39
    return 45

@lru_cache(None)
def tables(c,mode):
    levels=np.array([-4.125,-2.875,-1.75,-.8125,0,.875,1.875,3.125],'f4')
    t=np.zeros((128,16,8),'f4')
    s=np.zeros(128,'f4')
    for h in range(128):
        m=h%64
        if not m:continue
        pos=m-16 if m<32 else (m-40+1/3 if m<48 else m-56-1/3)
        if abs(pos)>10:pos=np.sign(pos)*(10+3*(abs(pos)-10))
        s[h]=np.float16(2.**((c-109)/9+pos/5))*(-1 if h>=64 else 1)
        for j in range(16):
            val=0.
            if m>=32 and mode not in ('scale','ridge0'):
                r=1+(7*(m-32)+3*(h//64))%15
                if mode=='constant':r=0
                if mode=='stripe':r=1
                val=(.3125 if m<48 else -.3125)*(-1 if (r&j).bit_count()%2 else 1)
            t[h,j]=levels+val
    return s,t

@lru_cache(2)
def factors(path,mode):
    h=np.load(path)
    d=len(h)
    h[np.diag_indices(d)]+=max(1e-10,.02*np.diag(h).mean())
    if mode=='ridge':h[np.diag_indices(d)]+=.15*np.diag(h)
    u=np.linalg.cholesky(h[::-1,::-1])[::-1,::-1].copy()
    js=np.arange(d).reshape(-1,16)
    blocks=u[js[:,:,None],js[:,None,:]]
    A=(u.reshape(d,-1,16).transpose(1,0,2)@np.linalg.inv(blocks)).transpose(1,0,2).reshape(d,d)
    diag=np.diagonal(blocks,axis1=1,axis2=2).copy()
    inner=blocks.transpose(0,2,1)/diag[:,:,None]
    weights=diag**2
    inner[:,np.arange(16),np.arange(16)]=weights/weights.mean(axis=-1,keepdims=True)
    return np.ascontiguousarray(A),np.ascontiguousarray(inner)

def compact(b):
    h=b[:,:,0].reshape(len(b),-1,16)
    bits=np.unpackbits(h[...,None],axis=-1,bitorder='little')[...,:7].reshape(len(b),-1,112)
    prefix=np.packbits(bits,axis=-1,bitorder='little')
    return np.concatenate([prefix,b[:,:,1:].reshape(len(b),-1,96)],axis=-1)

def encode(x,gram,mode,name):
    n,d=x.shape
    c=center(name)
    s,t=tables(c,mode)
    A,inner=factors(TEMP/(label(name)+'.npy'),'ridge' if mode.startswith('ridge') else 'fb')
    assert d%256==0 and x.dtype==A.dtype==inner.dtype==np.float32
    k=kernel()
    # split large vocabulary into row tiles to bound the feedback buffer
    out=np.empty((n,d//256,110),'u1')
    for start in range(0,n,8192):
        a=x[start:start+8192]
        r=len(a)
        e=np.zeros_like(a)
        y=np.empty((r,16),'f4')
        b=np.empty((d//16,r,7),'u1')
        for j in range(0,d,16):
            w=a[:,j:j+16]
            target=np.ascontiguousarray(w+e[:,:j]@A[:j,j:j+16] if j else w)
            k.s7_encode(ptr(target),ptr(inner[j//16]),ptr(s),ptr(t),ptr(b[j//16]),ptr(y),r,5,c)
            e[:,j:j+16]=w-y
        part=compact(b.transpose(1,0,2))
        out[start:start+r]=part
        decoded=decode(part,a.shape,mode,name)
        assert np.allclose(a-decoded,e,atol=2e-7,rtol=1.e-5)
    return out

def decode(b,shape,mode,name):
    s,t=tables(center(name),mode)
    z=np.empty(shape,'f4')
    assert z.size%256==0 and b.nbytes==z.size//256*110
    kernel().s7_read(ptr(b),ptr(s),ptr(t),ptr(z),z.size//256)
    return z
