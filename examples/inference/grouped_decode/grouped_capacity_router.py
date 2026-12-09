"""Reusable top-k router for optional expert assignments within an existing row tile."""
import torch
import triton
import triton.language as tl


@triton.jit
def allowance(BASE,EXTRA,CAP,N:tl.constexpr,S:tl.constexpr,E:tl.constexpr,T:tl.constexpr,TABLE=None,SECOND_TABLE=None):
    e=tl.program_id(0);i=tl.arange(0,S);at=i*E+e
    c=tl.sum(tl.load(BASE+at,i<N,other=0))
    more=tl.load(EXTRA+at,i<N,other=0)
    before=tl.cumsum(more)-more
    height=T if TABLE is None else tl.load(TABLE+e)
    space=(height-c%height)%height
    if SECOND_TABLE is not None:
        other=tl.load(SECOND_TABLE+e)
        space=tl.minimum(space,(other-c%other)%other)
    tl.store(CAP+at,tl.maximum(space-before,0),i<N)


@triton.jit
def greater(a,b):
    return tl.maximum(a,b)


@triton.jit
def rank_logits(X,BIAS,I,P,E:tl.constexpr,K:tl.constexpr,H:tl.constexpr,SCALE:tl.constexpr,
                BIASED:tl.constexpr,NORMALIZE:tl.constexpr):
    row=tl.program_id(0);e=tl.arange(0,E);j=tl.arange(0,H)
    s=tl.sigmoid(tl.load(X+row*E+e).to(tl.float32))
    priority=s+tl.load(BIAS+e).to(tl.float32) if BIASED else s
    bits=priority.to(tl.uint32,bitcast=True)
    ordered=bits^tl.where(bits>>31!=0,0xffffffff,0x80000000).to(tl.uint32)
    key=ordered.to(tl.uint64)*E+(E-1-e).to(tl.uint64)
    best=tl.gather(tl.sort(key,descending=True),j,0)
    ids=E-1-(best&(E-1)).to(tl.int32);raw=tl.gather(s,ids,0)
    if NORMALIZE:raw=tl.div_rn(raw,tl.sum(tl.where(j<K,raw,0.),0)+1.e-20)*SCALE
    tl.store(I+row*K+j,ids,j<K);tl.store(P+row*K+j,raw,j<K)


@triton.jit
def histograms(I,C,A,B:tl.constexpr,E:tl.constexpr,K:tl.constexpr,BASE:tl.constexpr,STRIDE:tl.constexpr,GROUP:tl.constexpr):
    group=tl.program_id(0);q=tl.arange(0,GROUP*STRIDE)
    row=group*GROUP+q//STRIDE;col=q%STRIDE
    mandatory=(row<B)&(col<BASE);optional=(row<B)&(col>=BASE)&(col<K)
    main=tl.load(I+row*K+col,mandatory,0);extra=tl.load(I+row*K+col,optional,0)
    e=tl.arange(0,E);dest=group*E+e
    tl.store(C+dest,tl.histogram(main,E)-tl.where(e==0,tl.sum((~mandatory).to(tl.int32),0),0))
    tl.store(A+dest,tl.histogram(extra,E)-tl.where(e==0,tl.sum((~optional).to(tl.int32),0),0))


@triton.jit
def ranked_histograms(I,A,B:tl.constexpr,E:tl.constexpr,K:tl.constexpr,BASE:tl.constexpr,NG:tl.constexpr):
    group=tl.program_id(0);rank=tl.program_id(1);token=group*32+tl.arange(0,32)
    valid=token<B;ids=tl.load(I+token*K+BASE+rank,valid,0);e=tl.arange(0,E)
    tl.store(A+(rank*NG+group)*E+e,tl.histogram(ids,E)-tl.where(e==0,tl.sum((~valid).to(tl.int32),0),0))


@triton.jit
def ranked_allowance(C,A,SPACE,N:tl.constexpr,S:tl.constexpr,EXTRA:tl.constexpr,E:tl.constexpr,T:tl.constexpr):
    e=tl.program_id(0);j=tl.arange(0,S);i=tl.arange(0,S*EXTRA)
    base=tl.sum(tl.load(C+j*E+e,j<N,0))
    count=tl.load(A+i*E+e,i<N*EXTRA,0)
    budget=(T-base%T)%T
    prior=tl.cumsum(count)-count
    tl.store(SPACE+i*E+e,tl.maximum(budget-prior,0),i<N*EXTRA)


@triton.jit
def select_routes(I,P,SPACE,OUT,WEIGHT,B:tl.constexpr,E:tl.constexpr,BASE:tl.constexpr,EXTRA:tl.constexpr,
                  K:tl.constexpr,H:tl.constexpr,GROUP:tl.constexpr,SCALE:tl.constexpr,ZERO:tl.constexpr,N_REAL=None,MASS_LIMIT:tl.constexpr=0,RANK_FIRST:tl.constexpr=False,NG:tl.constexpr=1,ZERO_EXTRA_WEIGHTS:tl.constexpr=False):
    group=tl.program_id(0);pos=tl.arange(0,GROUP*EXTRA)
    row=group*GROUP+pos//EXTRA
    valid=row<B
    if N_REAL is not None:valid=valid&(row<N_REAL)
    e=tl.load(I+row*K+BASE+pos%EXTRA,valid,E)
    segment=e+(pos%EXTRA)*(E+1) if RANK_FIRST else e
    ordered=tl.sort(segment*(GROUP*EXTRA)+pos,descending=False);key=ordered//(GROUP*EXTRA);original=ordered%(GROUP*EXTRA)
    prior=tl.gather(key,tl.maximum(pos-1,0),0)
    first=tl.associative_scan(tl.where((pos==0)|(prior!=key),pos,0),0,greater)
    expert=key%(E+1) if RANK_FIRST else key
    offset=(key//(E+1)*NG+group)*E+expert if RANK_FIRST else group*E+key
    room=tl.load(SPACE+offset,expert<E,0)
    accept=((pos-first)<room)&(expert<E)
    if ZERO:accept=tl.full((GROUP*EXTRA,),False,tl.int1)
    flags=tl.sort(original*2+accept.to(tl.int32),descending=False)%2
    token=group*GROUP+tl.arange(0,GROUP);col=tl.arange(0,H)
    a=tl.arange(0,EXTRA)
    weights=tl.load(P+token[:,None]*K+col[None,:],(token<B)[:,None]&(col<BASE)[None,:],0.)
    original_ids=tl.load(I+token[:,None]*K+col[None,:],(token<B)[:,None]&(col<BASE)[None,:],0)
    extra_w=tl.load(P+token[:,None]*K+BASE+a[None,:],(token<B)[:,None],0.)
    kept=tl.reshape(flags,(GROUP,EXTRA))!=0
    extra_w=tl.where(kept,extra_w,0.)
    if ZERO_EXTRA_WEIGHTS:
        # The original top-ten mass is restored while admitted optional IDs stay in the GEMM row map.
        extra_w=tl.full((GROUP,EXTRA),0.,tl.float32)
    if MASS_LIMIT==-2:
        target=tl.sum(tl.where(a[None,:]<2,extra_w,0.),1)
        extra_w*=tl.div_rn(target,tl.maximum(1.e-24,tl.sum(extra_w,1)))[:,None]
    elif MASS_LIMIT:
        extra_w*=tl.minimum(1.,MASS_LIMIT/tl.maximum(1,tl.sum(kept.to(tl.int32),1)))[:,None]
    norm=tl.sum(weights,1)+tl.sum(extra_w,1)+1.e-20
    tl.store(OUT+token[:,None]*K+col[None,:],original_ids,(token<B)[:,None]&(col<BASE)[None,:])
    tl.store(WEIGHT+token[:,None]*K+col[None,:],tl.div_rn(weights,norm[:,None])*SCALE,(token<B)[:,None]&(col<BASE)[None,:])
    extra_ids=tl.reshape(e,(GROUP,EXTRA))
    tl.store(OUT+token[:,None]*K+BASE+a[None,:],tl.where(kept,extra_ids,E+a[None,:]),(token<B)[:,None])
    tl.store(WEIGHT+token[:,None]*K+BASE+a[None,:],tl.div_rn(extra_w,norm[:,None])*SCALE,(token<B)[:,None])


class CapacityRouter:
    def __init__(self,b,experts,base,extra,scale,rank_first=False):
        assert experts&(experts-1)==0 and extra in (1,2,4,8,16) and base+extra<=experts
        self.b=b;self.e=experts;self.base=base;self.extra=extra;self.scale=scale
        self.groups=triton.cdiv(b,32)
        self.hist,self.request,self.space=[torch.empty((self.groups,experts),device='cuda',dtype=torch.int32) for _ in range(3)]
        self.rank_first=rank_first
        if rank_first:
            self.ranked=torch.empty((extra,self.groups,experts),device='cuda',dtype=torch.int32)
            self.ranked_space=torch.empty_like(self.ranked)
        self.buffers={}
        for k in (base,base+extra):
            shape=(b,k)
            self.buffers[k]=(torch.empty(shape,device='cuda',dtype=torch.int32),torch.empty(shape,device='cuda',dtype=torch.float32))
        shape=(b,base+extra)
        self.raw_i=torch.empty(shape,device='cuda',dtype=torch.int32);self.raw_p=torch.empty(shape,device='cuda',dtype=torch.float32)

    def __call__(self,logits,bias,k,tile=0,zero=False,second_tiles=None,mass_limit=0):
        assert logits.shape==(self.b,self.e) and logits.is_contiguous() and k in self.buffers
        table=tile if torch.is_tensor(tile) else None
        if table is not None:assert table.shape==(self.e,) and table.is_contiguous()
        if second_tiles is not None:assert second_tiles.shape==(self.e,) and second_tiles.is_contiguous()
        height=1 if table is not None else tile
        out,pr=self.buffers[k];limited=height>0 and k>self.base
        ids,p=(self.raw_i,self.raw_p) if limited else (out,pr)
        h=triton.next_power_of_2(k)
        rank_logits[(self.b,)](logits,bias if bias is not None else logits,ids,p,E=self.e,K=k,H=h,SCALE=self.scale,
                              BIASED=bias is not None,NORMALIZE=not limited,num_warps=4)
        if limited:return self.from_ranked(ids,p,tile,zero,second_tiles,mass_limit)
        return out,pr

    def from_ranked(self,ids,p,tile,zero=False,second_tiles=None,mass_limit=0):
        """Use pre-ranked proposals, e.g. after an expert-parallel all-gather."""
        k=self.base+self.extra;out,pr=self.buffers[k]
        assert ids.shape==p.shape==(self.b,k) and ids.is_contiguous() and p.is_contiguous()
        table=tile if torch.is_tensor(tile) else None
        height=1 if table is not None else tile
        h=triton.next_power_of_2(k)
        histograms[(self.groups,)](ids,self.hist,self.request,B=self.b,E=self.e,K=k,BASE=self.base,STRIDE=h,GROUP=32)
        space=self.space
        if self.rank_first:
            assert table is None and second_tiles is None
            ranked_histograms[(self.groups,self.extra)](ids,self.ranked,B=self.b,E=self.e,K=k,BASE=self.base,NG=self.groups)
            ranked_allowance[(self.e,)](self.hist,self.ranked,self.ranked_space,N=self.groups,S=triton.next_power_of_2(self.groups),
                                       EXTRA=self.extra,E=self.e,T=height,num_warps=4)
            space=self.ranked_space
        else:
            allowance[(self.e,)](self.hist,self.request,self.space,N=self.groups,S=triton.next_power_of_2(self.groups),E=self.e,
                                 T=height,TABLE=table,SECOND_TABLE=second_tiles,num_warps=1)
        select_routes[(self.groups,)](ids,p,space,out,pr,B=self.b,E=self.e,BASE=self.base,EXTRA=self.extra,
                K=k,H=h,GROUP=32,SCALE=self.scale,ZERO=zero,MASS_LIMIT=mass_limit,RANK_FIRST=self.rank_first,NG=self.groups,num_warps=2)
        return out,pr
