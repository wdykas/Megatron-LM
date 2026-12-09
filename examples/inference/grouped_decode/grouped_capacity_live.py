"""Bucket-independent admission for a changing number of live decode requests."""

import torch
import triton
import triton.language as tl
from grouped_capacity_router import CapacityRouter, rank_logits, select_routes


@triton.jit
def counts(ids,mask,expert,E:tl.constexpr):
    bins=tl.histogram(tl.where(mask,ids,0),E)
    return bins-tl.where(expert==0,tl.sum((~mask).to(tl.int32),0),0)


@triton.jit(do_not_specialize=['physical','live'])
def count_rows(IDS,PHYSICAL,REAL,EXTRA,physical,live,E:tl.constexpr,K:tl.constexpr,BASE:tl.constexpr,H:tl.constexpr):
    group=tl.program_id(0)
    pos=tl.arange(0,32*H)
    row=group*32+pos//H
    rank=pos%H
    valid=(row<physical)&(rank<BASE)
    real=valid&(row<live)
    optional=(row<live)&(rank>=BASE)&(rank<K)
    ids=tl.load(IDS+row*K+rank,valid|optional,0)
    expert=tl.arange(0,E)
    offset=group*E+expert
    tl.store(PHYSICAL+offset,counts(ids,valid,expert,E))
    tl.store(REAL+offset,counts(ids,real,expert,E))
    tl.store(EXTRA+offset,counts(ids,optional,expert,E))


@triton.jit
def joint_space(PHYSICAL,REAL,EXTRA,SPACE,GROUPS:tl.constexpr,H:tl.constexpr,E:tl.constexpr,T:tl.constexpr):
    expert=tl.program_id(0)
    group=tl.arange(0,H)
    offset=group*E+expert
    physical=tl.sum(tl.load(PHYSICAL+offset,group<GROUPS,0))
    real=tl.sum(tl.load(REAL+offset,group<GROUPS,0))
    count=tl.load(EXTRA+offset,group<GROUPS,0)
    remaining=tl.minimum((T-physical%T)%T,(T-real%T)%T)
    before=tl.cumsum(count)-count
    tl.store(SPACE+offset,tl.maximum(remaining-before,0),group<GROUPS)


class LiveRouter(CapacityRouter):
    def __init__(self,batch,extra=2):
        super().__init__(batch,512,10,extra,3.16)
        self.real=torch.empty_like(self.hist)

    def route(self,logits,bias,k,live,tile,zero=False,retain_zero=False,mass_limit=0):
        physical=logits.numel()//self.e
        assert logits.is_contiguous() and 0<live<=physical<=self.b
        out,probs=self.buffers[k]
        wide=k>self.base
        padded=triton.next_power_of_2(k)
        ids,scores=(self.raw_i,self.raw_p) if wide else (out,probs)
        rank_logits[(physical,)](logits,bias if bias is not None else logits,ids,scores,E=self.e,K=k,H=padded,
                  SCALE=self.scale,BIASED=bias is not None,NORMALIZE=not wide,num_warps=4)
        if wide:
            if not zero:
                count_rows[(self.groups,)](ids,self.hist,self.real,self.request,physical,live,E=self.e,K=k,BASE=self.base,H=padded)
                joint_space[(self.e,)](self.hist,self.real,self.request,self.space,GROUPS=self.groups,
                                       H=triton.next_power_of_2(self.groups),E=self.e,T=tile,num_warps=1)
            select_routes[(self.groups,)](ids,scores,self.space,out,probs,B=self.b,E=self.e,BASE=self.base,
                              EXTRA=self.extra,K=k,H=padded,GROUP=32,SCALE=self.scale,ZERO=zero,N_REAL=live,MASS_LIMIT=mass_limit,ZERO_EXTRA_WEIGHTS=retain_zero,num_warps=2)
        return probs[:physical],out[:physical]
