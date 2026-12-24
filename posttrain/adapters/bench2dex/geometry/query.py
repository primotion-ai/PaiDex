"""Single-observation, single-policy Bench2Dex inference."""


import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor

from .codec import TASKS, Codec
from posttrain.adapters.bench2dex.mt_model import build
from posttrain.adapters.bench2dex.mt_data import TASKS as ROUTE_TASKS, ROUTES
QWEN = "models/Qwen3.5-4B"

VIEWS = ("cam_stereo_left", "cam_wrist_left", "cam_wrist_right")


def render(processor, robot, images, instruction):
    if len(images) != 3:
        raise ValueError("Expected head-left, left wrist and right wrist")
    photos = []
    for image in images:
        if not isinstance(image, Image.Image):
            arr = np.asarray(image)
            if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError("Use RGB uint8 arrays or PIL images")
            image = Image.fromarray(arr)
        photos.append(image.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC))
    content = [{"type": "image", "image": x} for x in photos]
    content.append(
        {
            "type": "text",
            "text": f"Instruction: Robot: {robot}. {instruction}\nPredict the future hand actions.",
        }
    )
    options = (
        {"enable_thinking": False}
        if "enable_thinking" in str(processor.chat_template)
        else {}
    )
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=False,
        **options,
    )
    result = processor(
        text=[text],
        images=[photos],
        padding=True,
        return_tensors="pt",
        add_special_tokens=False,
    )
    if (
        result["image_grid_thw"].tolist() != [[1, 16, 16]] * 3
        or int((result["input_ids"] == processor.image_token_id).sum()) != 192
    ):
        raise ValueError("Unexpected visual token layout")
    return dict(result)


class Paidex:
    def __init__(self, checkpoint, device="cuda"):
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Choose cuda or cpu")
        self.processor = AutoProcessor.from_pretrained(QWEN, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        self.model = build(checkpoint, device=self.device).eval()
        self.codecs = {k: Codec(k) for k in TASKS}
        assert all(self.codecs[k].route == ROUTES[i] for i,k in enumerate(ROUTE_TASKS))

    @torch.inference_mode()
    def predict(
        self,
        task,
        images,
        instruction,
        qpos,
        *,
        names=None,
        seed=42,
        steps=10,
        return_raw=False,
    ):
        """Return 32 native joint targets, ordered by the active subset of names."""
        b = self.codecs[str(task).zfill(2)]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Supply a task instruction")
        q = np.asarray(qpos, dtype="f")
        if names is None:
            names = b.names
        names = list(names)
        if (
            q.shape != (len(names),)
            or len(names) != len(set(names))
            or not set(b.names).issubset(names)
        ):
            raise ValueError("Unexpected joint list or qpos shape")
        ix = [names.index(name) for name in b.names]
        q = q[ix]
        state = torch.from_numpy(b.state(q)).to(self.device)[None, None]
        inputs = {
            k: v.to(self.device)
            for k, v in render(self.processor, b.robot, images, instruction).items()
        }
        mask = b.mask.to(self.device)[None, None].expand(1, 32, -1)
        inputs['current_state'] = state
        route = torch.tensor([ROUTE_TASKS.index(str(task).zfill(2))],device=self.device)
        noise = torch.randn(
            (32, 67),
            device=self.device,
            generator=torch.Generator(device=self.device).manual_seed(int(seed)),
        )[None]
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            raw = (
                self.model.predict(inputs, mask, route, steps, noise)[0]
                .float()
                .cpu()
                .numpy()
            )
        result = b.decode(raw, q)[:, np.argsort(ix)]
        return (result, raw) if return_raw else result

