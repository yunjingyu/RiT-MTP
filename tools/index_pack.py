# RiT-MTP contributions. Copyright (c) 2026 BaireDon (yunjingyu)
# https://github.com/yunjingyu/RiT-MTP
# SPDX-License-Identifier: LicenseRef-RiT-MTP-Noncommercial-1.0
"""Build a per-head angular index once on the CPU, before loading the engine."""
from pathlib import Path
import hashlib, os, struct, sys, json
import numpy as np
import torch as T

T.set_num_threads(min(10, os.cpu_count() or 1))
T.set_grad_enabled(False)
T.manual_seed(1512)
V, D, G, B = 248320, 2048, 1024, 248
if len(sys.argv) != 3:
    raise SystemExit("Usage: python index_pack.py MODEL.basalt EMPTY_PROFILE_DIR")
pack, dest = map(Path,sys.argv[1:])
dest.mkdir(parents=True, exist_ok=True)
if any(dest.iterdir()):
    raise SystemExit("Choose a new empty profile directory for this pack.")
with pack.open('rb') as f:
    signature,version,count = struct.unpack('<8sII',f.read(16))
    if (signature,version)!=(b'BASALTMF',2) or not 1<=count<=1024:
        raise ValueError("Expected a Basalt v2 pack")
    table={}
    for i in range(count):
        f.seek(64+i*128)
        key,off,size=struct.unpack('<64sQQ',f.read(80))
        table[key.split(b'\0')[0].decode()] = off,size
    def read(key):
        off,size=table[key]
        f.seek(off)
        return f.read(size)
    meta=json.loads(read('meta'))
    if 'head_i8' in table:
        desc=meta['head_i8']
        if (desc['out'],desc['in'],desc['scales_offset'])!=(V,D,V*D):
            raise ValueError("Unsupported INT8 head")
        data=read('head_i8')
        raw=np.frombuffer(data,'i1',V*D).reshape(V,D)
        scales=np.frombuffer(data,'<f4',V,V*D)
        W=T.from_numpy(raw.astype('f')).mul_(T.from_numpy(scales.copy())[:,None])
    else:
        desc=meta['tensors']['output.weight']
        if desc['type']!='Q6_K' or desc['shape']!=[D,V] or desc['bytes']!=V*1680:
            raise ValueError("Unsupported output projection")
        f.seek(table['gguf'][0]+desc['offset'])
        data=f.read(V*1680)
        raw=np.frombuffer(data,'u1').reshape(V,1680)
        z=raw.reshape(V,8,210)
        scales=z[:,:,192:208].copy().view('i1')
        d=z[:,:,208:210].copy().view('<f2').astype('f')
        out=np.empty((V,8,256),'f')
        for j in range(8):
            offset=j//4*64+j%2*32
            lo=z[:,:,offset:offset+32]>>(4*((j//2)%2))
            hi=z[:,:,128+j//4*32:160+j//4*32]>>(2*(j%4))
            q=((lo&15)|((hi&3)<<4)).astype('f')-32
            out[:,:,j*32:j*32+32]=d*q*scales[:,:,j*2:j*2+2].repeat(16,-1)
        W=T.from_numpy(out.reshape(V,D))
    mp=np.frombuffer(read('mtp/draft_vocab'),'<i4')
    # Cold start. Use only IDs from this pack, with no external training profile.
    hot=mp[:512].copy()
    if len(np.unique(hot))!=512 or hot.min()<0 or hot.max()>=V: raise ValueError("Invalid hot IDs")
def norm(x):
    return T.nn.functional.normalize(x,dim=-1)
Y=norm(W.sub_(W.mean(0)))
ids=T.arange(V).view(1,V)
for level in range(10):
    g,k=ids.shape
    if k%2:
        ids=T.nn.functional.pad(ids,(0,1),value=-1)
        k+=1
    y=Y[ids].masked_fill_((ids<0).unsqueeze(2),0)
    axis=norm(T.randn(g,D))
    for _ in range(5):
        sim=T.bmm(y,axis.unsqueeze(-1)).squeeze(-1)
        order=sim.argsort(1)
        signs=T.ones_like(sim).scatter_(1,order[:,:k//2],-1.)
        axis=norm(T.bmm(signs.unsqueeze(1),y).squeeze(1))
    ids=ids.gather(1,order).view(g*2,k//2)
    del y
def centroid():
    return norm(Y[ids].masked_fill_((ids<0).unsqueeze(2),0).mean(1))
centers=centroid()
for _ in range(3):
    scores=Y@centers.T
    dst=T.full((G*B,),-1,dtype=T.long)
    left=T.arange(V)
    count=T.zeros(G,dtype=T.long)
    while left.numel():
        logits=scores[left].masked_fill_(count[None,:]>=B,-T.inf)
        val,bkt=logits.max(1)
        seq=val.argsort(descending=True)
        seq=seq[T.argsort(bkt[seq],stable=True)]
        h=bkt[seq]
        per=T.zeros_like(count).scatter_add_(0,h,T.ones_like(h))
        slot=T.arange(len(h))+(count-per.cumsum(0)+per)[h]
        ok=slot<B
        dst[h[ok]*B+slot[ok]]=left[seq[ok]]
        count=(count+per).clamp_max(B)
        left=left[seq[~ok]]
        del logits
    ids=dst.reshape(G,B)
    centers=centroid()
    del scores
assert T.isfinite(centers).all() and T.equal(ids[ids>=0].sort().values,T.arange(V))
tmp=dest/'full.idx.next'
with tmp.open('wb') as f:
    f.write(struct.pack('<4i',V,G,B,D))
    raw[::1024,:32].tofile(f)
    centers.half().numpy().tofile(f)
    ids.int().numpy().tofile(f)
    hot.tofile(f)
tmp.replace(dest/'full.idx')
print('Built',pack.name,hashlib.sha256(data).hexdigest())
