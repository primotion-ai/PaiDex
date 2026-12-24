"""Physical errors for normalized t0-relative head9 trajectories."""
import torch
from torch.nn import functional as F

HEAD_METRIC_NAMES = ('head_pose_mse', 'head_translation_ade_cm', 'head_translation_fde_cm',
                     'head_rotation_mean_deg', 'head_rotation_final_deg', 'head_rotation_degenerate_fraction')


def head_rotation(values, rotation_scale=.1):
    six = values[...,3:].float()*rotation_scale + values.new_tensor([1,0,0,0,1,0]).float()
    a, b = six[...,:3], six[...,3:]
    bad_a = a.norm(dim=-1,keepdim=True) < 1e-7
    a = torch.where(bad_a, torch.tensor([1.,0.,0.],device=a.device), a)
    first = F.normalize(a,dim=-1)
    second = b - (first*b).sum(-1,keepdim=True)*first
    bad_b = second.norm(dim=-1,keepdim=True) < 1e-7
    fallback = F.one_hot(first.abs().argmin(-1),num_classes=3).to(first.dtype)
    fallback = fallback - (fallback*first).sum(-1,keepdim=True)*first
    second = F.normalize(torch.where(bad_b,fallback,second),dim=-1)
    return torch.stack((first,second,torch.cross(first,second,dim=-1)),dim=-1), (bad_a|bad_b).squeeze(-1)


@torch.no_grad()
def head_pose_metrics(prediction, target, translation_scale=.03, rotation_scale=.1, normalizer=None):
    """Return one score per window. Rotation is geodesic SO(3) error in degrees.

    During training the caller supplies an x1 estimate from the sampled flow time;
    open-loop validation supplies the integrated trajectory from pure noise.
    """
    if prediction.shape != target.shape or prediction.ndim != 3 or prediction.shape[-1] != 9:
        raise ValueError('Expected matching [B,H,9] head trajectories')
    pred, gt = prediction.detach().float(), target.detach().float()
    if normalizer is not None:
        pred, gt = normalizer.decode(pred), normalizer.decode(gt)
    distance = (pred[...,:3]-gt[...,:3]).norm(dim=-1)*translation_scale*100
    rp,bad = head_rotation(pred,rotation_scale)
    rt,_ = head_rotation(gt,rotation_scale)
    relative = rp.transpose(-1,-2)@rt
    skew = torch.stack((relative[...,2,1]-relative[...,1,2],relative[...,0,2]-relative[...,2,0],
                        relative[...,1,0]-relative[...,0,1]),dim=-1)
    sine = skew.norm(dim=-1)*.5
    cosine = (relative.diagonal(dim1=-2,dim2=-1).sum(-1)-1)*.5
    angles = torch.rad2deg(torch.atan2(sine,cosine))
    return dict(head_pose_mse=(pred-gt).square().mean((1,2)),
                head_translation_ade_cm=distance.mean(1),head_translation_fde_cm=distance[:,-1],
                head_rotation_mean_deg=angles.mean(1),head_rotation_final_deg=angles[:,-1],
                head_rotation_degenerate_fraction=bad.float().mean(1))
