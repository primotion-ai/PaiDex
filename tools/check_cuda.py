"""Run a small gated delta rule backward pass before loading policy weights."""

import shutil
import torch


def main():
    if not torch.cuda.is_available():
        raise SystemExit("Select one visible CUDA GPU before running this check.")
    from fla.ops.common.backends.tilelang import TileLangBackend
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    print(torch.cuda.get_device_name(), torch.__version__, "CUDA", torch.version.cuda)
    print("nvcc", shutil.which("nvcc"), "TileLang available", TileLangBackend.is_available(),
          "enabled", TileLangBackend.is_enabled())
    torch.manual_seed(42)
    shape = (1, 256, 8)
    def random(*dims, dtype=torch.bfloat16):
        return torch.randn(*dims, device="cuda", dtype=dtype, requires_grad=True)

    q, k, v = (random(*shape, 128) for _ in range(3))
    gate = random(*shape, dtype=torch.float32)
    beta = random(*shape)
    out, _ = chunk_gated_delta_rule(
        q, k, v, g=torch.nn.functional.logsigmoid(gate), beta=beta.sigmoid(),
        use_qk_l2norm_in_kernel=True,
    )
    loss = out.float().square().mean()
    loss.backward()
    grads = torch.stack([x.grad.float().norm() for x in (q, k, v, gate, beta)])
    if not torch.isfinite(loss) or not (torch.isfinite(grads) & (grads > 0)).all():
        raise FloatingPointError("Invalid loss or gradients")
    print("FLA backward passed", loss.item(), grads.tolist())


if __name__ == "__main__":
    main()
