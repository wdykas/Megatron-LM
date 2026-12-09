"""Check optional ranks, normalization and both shape families against independent Torch."""
import json
import sys
from pathlib import Path
import torch
from grouped_capacity_router import CapacityRouter
from route_capacity import admit


@torch.inference_mode()
def run(lane):
    e,b=map(int,lane.split('-'));base,extra,scale=(6,1,2.5) if e==128 else (10,2,3.16)
    rng=torch.Generator(device='cuda').manual_seed(8442+b);gate=CapacityRouter(b,e,base,extra,scale);rows=[]
    for ties in (False,True):
        logits=torch.randint(-64,65,(b,e),device='cuda',generator=rng).float()/16
        bias=None if ties else (torch.arange(e,device='cuda')/100000.)
        s=logits.sigmoid();priority=s if bias is None else s+bias
        ref=priority.argsort(dim=1,descending=True,stable=True)[:,:base+extra]
        for k,tile,zero in [(base,0,False),(base+extra,0,False),(base+extra,8,False),(base+extra,32,False),(base+extra,64,True)]:
            ids,p=gate(logits,bias,k,tile,zero);rr=ref[:,:k].clone()
            mask=torch.ones_like(rr,dtype=torch.bool)
            if tile:
                main=torch.zeros_like(s,dtype=torch.bool).scatter_(1,rr[:,:base],True)
                accepted=admit(main,rr[:,base:],tile)
                if zero:accepted.fill_(False)
                mask[:,base:]=accepted
            weight=s.gather(1,rr)*mask;weight=scale*weight/weight.sum(1,keepdim=True)
            if tile:rr[:,base:]=torch.where(mask[:,base:],rr[:,base:],e+torch.arange(extra,device='cuda'))
            assert torch.equal(ids,rr),(k,b,tile,int((ids!=rr).sum()))
            torch.testing.assert_close(p,weight,rtol=2.e-6,atol=3.e-7)
            if tile:
                a=rr[:,base:];n=rr[:,:base].flatten().bincount(minlength=e)
                total=n+a[mask[:,base:]].bincount(minlength=e)
                assert torch.equal((n+tile-1)//tile,(total+tile-1)//tile)
            rows.append(dict(k=k,tile=tile,zero=zero,tied=ties,max_error=float((p-weight).abs().max())))
    # Exercise arbitrary, potentially non-nested per-projection tile heights.
    expert=torch.arange(e,device='cuda')
    t1=torch.where(expert%2==0,16,48).int()
    t2=torch.where(expert%3==0,24,32).int()
    ids,p=gate(logits,bias,base+extra,tile=t1,second_tiles=t2)
    mask=torch.zeros_like(s,dtype=torch.bool).scatter_(1,ref[:,:base],True)
    main=mask.sum(0);tail=ref[:,base:]
    room=torch.minimum((-main)%t1,(-main)%t2)
    prior=torch.nn.functional.one_hot(tail.flatten(),e).cumsum(0)
    ordinal=prior.gather(1,tail.reshape(-1,1)).reshape_as(tail)
    ok=ordinal<=room[tail]
    assert torch.equal(ids[:,base:]<e,ok) and torch.equal(ids[:,base:][ok].long(),tail[ok])
    total=main+tail[ok].bincount(minlength=e)
    for t in (t1,t2):assert torch.equal((main+t-1)//t,(total+t-1)//t)
    weights=s.gather(1,ref)
    weights[:,base:]*=ok
    torch.testing.assert_close(p,weights/weights.sum(1,keepdim=True)*scale,atol=3.e-7,rtol=2.e-6)
    rows.append(dict(two_projection_tables=True,admitted=int(ok.sum())))
    Path('results').mkdir(exist_ok=True)
    Path(f'results/grouped-capacity-check-E{e}-B{b}.json').write_text(json.dumps(rows))
    print('capacity gate exact routed IDs',e,b,flush=True)


if __name__=='__main__':run(sys.argv[1])
