"""Select optional expert assignments subject to the available row budget."""
import torch


def admit(base_mask, candidates, tile,priority=None):
    """Within an expert's last tile, use stable row order or highest candidate score."""
    tokens,extra=candidates.shape
    counts=base_mask.sum(0)
    flat=candidates.flatten()
    if priority is None:order=flat.argsort(stable=True)
    else:
        score_order=priority.flatten().argsort(descending=True,stable=True)
        order=score_order[flat[score_order].argsort(stable=True)]
    sorted_ids=flat[order]
    places=torch.arange(len(order),device=order.device)
    begins=torch.searchsorted(sorted_ids,sorted_ids)
    spare=(-counts)%tile
    admitted=torch.empty(len(flat),device=order.device,dtype=torch.bool)
    admitted.scatter_(0,order,places-begins<spare[sorted_ids])
    return admitted.view(tokens,extra)
