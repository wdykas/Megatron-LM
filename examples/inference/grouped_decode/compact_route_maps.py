"""Build capped top-twelve routes and compact native FC1/FC2 maps in the same admission pass."""
import torch
import triton
import triton.language as tl


@triton.jit
def _maximum(x,y):
    return tl.maximum(x,y)


@triton.jit
def _live(row,LIVE,B:tl.constexpr,TYPE:tl.constexpr):
    if TYPE==0:return row<B
    elif TYPE==1:return (row<B)&(row<tl.load(LIVE))
    else:return (row<B)&(tl.load(LIVE+row,row<B,0)!=0)


@triton.jit
def _hist(R,A,CB,CA,LIVE,B:tl.constexpr,H:tl.constexpr,K:tl.constexpr,TYPE:tl.constexpr):
    c=tl.program_id(0);q=tl.arange(0,H*16);t=c*H+q//16;j=q%16
    v=_live(t,LIVE,B,TYPE)&(j<10);w=_live(t,LIVE,B,TYPE)&(j<2);e=tl.arange(0,512)
    a=tl.load(R+t*10+j,v,0)
    tl.store(CB+c*512+e,tl.histogram(a,512)-tl.where(e==0,tl.sum((~v).to(tl.int32)),0))
    if K==12:
        b=tl.load(A+t*2+j,w,0)
        tl.store(CA+c*512+e,tl.histogram(b,512)-tl.where(e==0,tl.sum((~w).to(tl.int32)),0))


@triton.jit
def _budget(CB,CA,ALLOW,BEFORE,TOTAL,N:tl.constexpr,S:tl.constexpr,TILE:tl.constexpr,MODE:tl.constexpr):
    e=tl.program_id(0);c=tl.arange(0,S);addr=c*512+e
    b=tl.load(CB+addr,c<N,0);amount=tl.sum(b)
    if MODE==1:space=(TILE-amount%TILE)%TILE
    elif MODE==2:space=0
    else:space=2147483647
    if MODE==2:kept=tl.full((S,),0,tl.int32)
    else:
        a=tl.load(CA+addr,c<N,0)
        earlier=tl.cumsum(a)-a;kept=tl.minimum(a,tl.maximum(0,space-earlier))
    n=b+kept
    tl.store(ALLOW+addr,kept,c<N);tl.store(BEFORE+addr,tl.cumsum(n)-n,c<N);tl.store(TOTAL+e,tl.sum(n))


@triton.jit
def _offset(TOTAL,OFFSET,LO:tl.constexpr,END:tl.constexpr):
    e=tl.arange(0,512);n=tl.load(TOTAL+e)
    n=tl.where((e>=LO)&(e<END),n,0)
    tl.store(OFFSET+e,tl.cumsum(n)-n);tl.store(OFFSET+512,tl.sum(n))


@triton.jit
def _scatter(R,P,A,Q,AP,RO,PO,AL,PRE,OFFSET,P2U,U2P,EX,LIVE,B:tl.constexpr,H:tl.constexpr,
             K:tl.constexpr,TILE:tl.constexpr,MODE:tl.constexpr,SINGLE:tl.constexpr,LO:tl.constexpr,END:tl.constexpr,TYPE:tl.constexpr):
    blk=tl.program_id(0);z=tl.arange(0,H*16);r=z%16;t=blk*H+z//16;rows=blk*H+tl.arange(0,H)
    evec=tl.arange(0,512);live=_live(t,LIVE,B,TYPE);base=live&(r<10);rid=tl.load(R+t*10+r,base,0)
    if SINGLE:
        hist=tl.histogram(rid,512)-tl.where(evec==0,tl.sum((~base).to(tl.int32)),0)
    if K==12:
        u=tl.arange(0,H*2);tu=blk*H+u//2;valid_extra=_live(tu,LIVE,B,TYPE);ex=tl.load(A+tu*2+u%2,valid_extra,0)
        if MODE==1:
            if SINGLE and B<=TILE:keep=tl.gather(hist,ex,0)>0
            else:
                keys=tl.sort(tl.where(valid_extra,ex,512)*(H*2)+u);ordered=keys//(H*2);orig=keys%(H*2)
                prior=tl.gather(ordered,tl.maximum(u-1,0),0)
                start=tl.associative_scan(tl.where((u==0)|(ordered!=prior),u,0),0,_maximum)
                if SINGLE:
                    n=tl.gather(hist,tl.minimum(ordered,511),0);cap=(TILE-n%TILE)%TILE
                else:cap=tl.load(AL+blk*512+ordered,ordered<512,0)
                keep=tl.sort(orig*2+((u-start)<cap).to(tl.int32))%2!=0
        elif MODE==2:keep=tl.full((H*2,),False,tl.int1)
        else:keep=tl.full((H*2,),True,tl.int1)
        keep=keep&valid_extra
        if SINGLE:
            ah=tl.histogram(tl.where(keep,ex,0),512)-tl.where(evec==0,tl.sum((~keep).to(tl.int32)),0)
            hist+=ah
        extra_e=tl.gather(ex,(z//16)*2+tl.maximum(0,tl.minimum(1,r-10)),0)
        active=tl.gather(keep.to(tl.int32),(z//16)*2+tl.maximum(0,tl.minimum(1,r-10)),0)!=0
        allowed=base|(live&(r>=10)&(r<K)&active)
        routed=tl.where(r<10,rid,extra_e)
        p=tl.reshape(tl.load(P+t*10+r,base,0.),(H,16));q=tl.reshape(tl.load(Q+t*10+r,base,0.),(H,16))
        q=tl.where(q==0.,p,q);pa=tl.reshape(tl.where(keep,tl.load(AP+tu*2+u%2,valid_extra,0.),0.),(H,2))
        more=tl.sum(pa,1);scale=tl.sum(p,1)/tl.maximum(tl.sum(q,1)+more,1.e-24)
        base_p=tl.reshape(tl.where((more>0.)[:,None],q*scale[:,None],p),(H*16,))
        extra_p=tl.gather(tl.reshape(pa*scale[:,None],(H*2,)),(z//16)*2+tl.maximum(0,tl.minimum(1,r-10)),0)
        tl.store(RO+t*K+r,tl.where(allowed,routed,512+tl.maximum(0,r-10)),(t<B)&(r<K))
        tl.store(PO+t*K+r,tl.where(r<10,base_p,extra_p),(t<B)&(r<K))
    else:
        allowed=base;routed=rid
        if TYPE!=0:
            tl.store(RO+t*K+r,tl.where(base,rid,512),(t<B)&(r<K))
            tl.store(PO+t*K+r,tl.load(P+t*10+r,base,0.),(t<B)&(r<K))
    if SINGLE:
        remote_size=tl.sum(tl.where(evec<LO,hist,0));hist=tl.where((evec>=LO)&(evec<END),hist,0)
        offset=tl.cumsum(hist)-hist
        tl.store(OFFSET+evec,offset);tl.store(OFFSET+512,tl.sum(hist))
    # Each sorted key carries the original token-major assignment. Within an expert
    # this is the same token order used by the native three-kernel dispatcher.
    packed=tl.sort(tl.where(allowed,routed,512)*(H*16)+z)
    e=packed//(H*16);i=packed%(H*16);valid=(e>=LO)&(e<END)
    if SINGLE:target=z-remote_size
    else:
        last=tl.gather(e,tl.maximum(z-1,0),0);start=tl.associative_scan(tl.where((z==0)|(last!=e),z,0),0,_maximum)
        target=tl.load(OFFSET+e,valid,0).to(tl.int32)+tl.load(PRE+blk*512+e,valid,0)+z-start
    token=blk*H+i//16;rank=i%16;source=rank*B+token
    tl.store(P2U+target,source,valid);tl.store(EX+target,e-LO,valid)
    tl.store(U2P+source,tl.where(valid,target,-1),(token<B)&(rank<K))


@triton.jit
def _expand(X,PR,OFFSET,P2U,Y,S,B:tl.constexpr,K:tl.constexpr,H:tl.constexpr,BM:tl.constexpr):
    m=tl.program_id(0)*BM+tl.arange(0,BM);a=tl.arange(0,1024);n=tl.load(OFFSET+512).to(tl.int32)
    src=tl.load(P2U+m,m<n,0);token=src%B;rank=src//B
    val=tl.load(X+token[:,None]*H+a[None,:],(m[:,None]<n)&(a[None,:]<H),0.)
    tl.store(Y+m[:,None]*H+a[None,:],val,(m[:,None]<n)&(a[None,:]<H))
    tl.store(S+m,tl.load(PR+token*K+rank,m<n,0.),m<n)


class MapRouter:
    def __init__(self,b,k=12,chunk=32,lo=0,end=512):
        self.b=b;self.k=k;self.lo=lo;self.end=end;self.h=min(chunk,triton.next_power_of_2(b));self.n=triton.cdiv(b,self.h)
        def empty(shape,dtype=torch.int32):return torch.empty(shape,device='cuda',dtype=dtype)
        self.r=empty((b,k));self.p=empty((b,k),torch.float32)
        self.cb,self.ca,self.allow,self.before=[empty((self.n,512)) for _ in range(4)]
        self.total=empty((512,));self.offset=empty((513,),torch.int64)
        self.p2u,self.u2p,self.ex=[empty((b*k,)) for _ in range(3)]
        self.x=empty((b*k,768),torch.bfloat16);self.scale=empty((b*k,),torch.float32)

    def apply(self,op,mode,tile=64,expand=0,valid_tokens=None,live_mask=None):
        x,r,p,a,q,ap=op;code={'stock':2,'zero':2,'bounded':1,'wide':0}[mode]
        if valid_tokens is not None and live_mask is not None:raise ValueError('Pass one liveness representation')
        if valid_tokens is not None and (valid_tokens.numel()!=1 or valid_tokens.device!=r.device):raise ValueError('valid_tokens must be one device scalar')
        if live_mask is not None and (live_mask.numel()!=self.b or not live_mask.is_contiguous() or live_mask.device!=r.device):raise ValueError('live_mask must have one contiguous entry per physical row')
        typ=1 if valid_tokens is not None else 2 if live_mask is not None else 0;live=valid_tokens if typ==1 else live_mask if typ==2 else r
        if self.n>1:
            _hist[(self.n,)](r,a,self.cb,self.ca,live,B=self.b,H=self.h,K=self.k,TYPE=typ)
            _budget[(512,)](self.cb,self.ca,self.allow,self.before,self.total,N=self.n,S=triton.next_power_of_2(self.n),TILE=tile,MODE=code,num_warps=1)
            _offset[(1,)](self.total,self.offset,LO=self.lo,END=self.end)
        _scatter[(self.n,)](r,p,a,q,ap,self.r,self.p,self.allow,self.before,self.offset,self.p2u,self.u2p,self.ex,live,
                           TYPE=typ,B=self.b,H=self.h,K=self.k,TILE=tile,MODE=code,SINGLE=self.n==1,LO=self.lo,END=self.end,num_warps=4)
        ids,prob=(r,p) if self.k==10 and typ==0 else (self.r,self.p)
        buffers=(self.offset[self.lo:self.end+1],self.p2u,self.u2p,self.ex)
        if expand:buffers+=self.expand(x,prob,expand)
        return ids,prob,buffers

    def expand(self,x,prob,block_rows):
        _expand[(triton.cdiv(self.b*self.k,block_rows),)](x,prob,self.offset,self.p2u,self.x,self.scale,
                                             B=self.b,K=self.k,H=768,BM=block_rows,num_warps=4)
        return self.x,self.scale
