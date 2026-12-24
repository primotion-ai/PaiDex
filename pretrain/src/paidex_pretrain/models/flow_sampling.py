"""Training noise distributions in Paidex's clean-progress time convention."""
import torch


def sample_flow_times(batch_size, device, dtype, distribution="legacy_beta"):
    b = torch.distributions.Beta(1.5, 1.0).sample((batch_size,))
    if distribution == "legacy_beta":
        return b.to(device=device, dtype=dtype) * 0.999
    if distribution == "pi05":
        # q=1-t=.001+.999*Beta(1.5,1), the OpenPI noise coefficient.
        # Transform in float32 before conversion; velocity remains action-noise.
        return (0.999 * (1.0 - b)).to(device=device, dtype=dtype)
    raise ValueError(f"Unknown flow time distribution: {distribution}")
