"""Dual-resolution current-frame input on top of the immutable mixed-data loader."""
import bisect
import io
import os

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from paidex_pretrain.data.joint58_dataset import Joint58Dataset, local_path
from paidex_pretrain.data.joint67_dataset import Joint67Dataset
from paidex_pretrain.data.left_camera_frame import LEFT_CAMERA_KEY
from paidex_pretrain.data.collate import MultimodalCollator
from paidex_pretrain.data.video32_h265_dataset import Video32Dataset


def phoenix_pixels(image, image_size=256):
    """Raw RGB -> 256px bicubic, matching Phoenix-MWA online backbone preprocessing."""
    x = torch.from_numpy(np.array(image.convert('RGB'), copy=True)).permute(2, 0, 1).float() / 255
    return F.interpolate(x[None], size=(image_size, image_size), mode='bicubic', align_corners=False)[0].clamp(0, 1)


class PhoenixJoint58Dataset(Joint58Dataset):
    def read_raw(self, index, load_image=True):
        sample = super().read_raw(index, load_image=False)
        if not load_image:
            return sample
        pos = bisect.bisect_right(self.ends, index)
        entry = self.shards[pos]
        row_id = sample['archive_row']
        package = self._package(entry)
        row = package['table'].slice(row_id, 1).to_pylist()[0]
        if entry.get('example_only'):
            ref = package['refs'][row_id]
            if any(ref[k] != row[k] for k in ('observation_row', 'timestamp', 'action_source_rows')):
                raise ValueError('Example image/source row mismatch')
            source = local_path(package['folder'], ref['image'])
        else:
            if (row['image_archive'] != 'images.tar' or not row['image_member'].startswith(LEFT_CAMERA_KEY + '/')
                    or row['image_offset'] < 0 or row['image_length'] <= 0):
                raise ValueError('Expected package-local current left camera image')
            if package['image'] is None:
                self._receipt(package['folder'], entry, check_images=True)
                package['image'] = (package['folder'] / 'images.tar').open('rb')
            payload = os.pread(package['image'].fileno(), row['image_length'], row['image_offset'])
            if len(payload) != row['image_length']:
                raise ValueError('Truncated current-frame payload')
            source = io.BytesIO(payload)
        with Image.open(source) as image:
            rgb = image.convert('RGB')
            # Decode once, independently resize both branches from the same t0.
            sample['images'] = [rgb.resize((self.config['image_size'],) * 2)]
            if int(self.config.get('phoenix_image_size', 256)) == 448:
                # Both branches use exactly the same resized current RGB area.
                sample['phoenix_pixels'] = phoenix_pixels(sample['images'][0], 448)
            else:
                sample['phoenix_pixels'] = phoenix_pixels(rgb)
        return sample


class PhoenixJoint67Dataset(Joint67Dataset, PhoenixJoint58Dataset):
    """Same current RGB branches, plus cached head9 prediction targets."""


class PhoenixVideo32Dataset(Video32Dataset):
    """Decode the indexed independent t0 image once for both frozen/trainable towers."""
    def read_raw(self, index, load_image=True):
        sample = super().read_raw(index, load_image=load_image)
        if load_image:
            if self.config.get('phoenix_image_size') != 448:
                raise ValueError('Video32 Phoenix experiment requires matching 448px current RGB')
            sample['phoenix_pixels'] = phoenix_pixels(sample['images'][0], 448)
            sample['_video32_sample_index'] = int(index)
        return sample


class PhoenixCollator(MultimodalCollator):
    def __init__(self, processor, *args, phoenix_config=None, **kwargs):
        if (kwargs.get('augmentation') or {}).get('enabled'):
            raise ValueError('Phoenix branch currently requires augmentation disabled')
        if kwargs.get('supervise_subtask', True):
            raise ValueError('Phoenix experiment requires supervise_subtask=False')
        super().__init__(processor, *args, **kwargs)
        self.channel_concat = (phoenix_config or {}).get('fusion_type') == 'channel_concat_merger'
        self.record_sample_indices = bool((phoenix_config or {}).get('record_sample_indices',False))
        self.phoenix_tokens = 0 if self.channel_concat else 256
        self.image_id = processor.tokenizer.convert_tokens_to_ids('<|image_pad|>')
        self.start_id = processor.tokenizer.convert_tokens_to_ids('<|vision_start|>')
        self.end_id = processor.tokenizer.convert_tokens_to_ids('<|vision_end|>')

    def __call__(self,samples):
        batch=super().__call__(samples)
        if self.record_sample_indices:
            batch['_sample_indices']=torch.tensor([s['_video32_sample_index'] for s in samples],dtype=torch.long)
        return batch

    def encode(self, samples, kind):
        if kind != 'conditioned':
            raise ValueError('Phoenix experiment supports the action-conditioned prefix only')
        if any(len(s['images']) != 1 for s in samples):
            raise ValueError('Phoenix expects exactly one current left-camera image')
        encoded = dict(super().encode(samples, kind))
        ids, valid = encoded['input_ids'], encoded['attention_mask']
        if any(k not in ('input_ids', 'attention_mask', 'mm_token_type_ids', 'pixel_values', 'image_grid_thw') for k in encoded):
            raise ValueError(f'Unexpected Qwen processor fields: {list(encoded)}')
        types = encoded.get('mm_token_type_ids', ids.eq(self.image_id).long())
        merge = self.processor.image_processor.merge_size
        grid = encoded['image_grid_thw']
        if grid.shape != (len(samples), 3) or not torch.all(grid == grid.new_tensor([1, 14*merge, 14*merge])):
            raise ValueError('Phoenix fusion requires Qwen merged 14x14 image tokens')
        if self.channel_concat:
            if any(s['images'][0].size != (448,448) or s.get('phoenix_pixels', torch.empty(0)).shape != (3,448,448) for s in samples):
                raise ValueError('Channel concat requires matching Qwen/Phoenix 448px current images')
            if not torch.all(((ids == self.image_id) & valid.bool()).sum(-1) == 196):
                raise ValueError('Channel concat must preserve 196 visual placeholders')
            encoded['phoenix_pixels'] = torch.stack([s['phoenix_pixels'] for s in samples])
            return encoded
        rows, masks, modality, phoenix_masks = [], [], [], []
        n = self.phoenix_tokens
        for i in range(len(samples)):
            ends = ((ids[i] == self.end_id) & valid[i].bool()).nonzero().flatten()
            if ends.numel() != 1:
                raise ValueError('Expected exactly one vision_end token')
            at = int(ends[0]) + 1
            if int(((ids[i] == self.image_id) & valid[i].bool()).sum()) != 196:
                raise ValueError('Expected exactly 196 original Qwen image placeholders')
            def insert(row, middle):
                return torch.cat((row[:at], row.new_tensor(middle), row[at:]))
            # A second visual block, with separate boundary markers. Pad IDs
            # reserve embeddings but are valid visual tokens, not padding.
            rows.append(insert(ids[i], [self.start_id] + [self.processor.tokenizer.pad_token_id]*n + [self.end_id]))
            masks.append(insert(valid[i], [1]*(n+2)))
            modality.append(insert(types[i], [0] + [1]*n + [0]))
            phoenix_masks.append(insert(torch.zeros_like(ids[i], dtype=torch.bool), [False] + [True]*n + [False]))
        encoded.update(input_ids=torch.stack(rows), attention_mask=torch.stack(masks),
                       mm_token_type_ids=torch.stack(modality), phoenix_token_mask=torch.stack(phoenix_masks))
        if any('phoenix_pixels' not in sample for sample in samples):
            raise ValueError('Missing independently preprocessed current frame: use PhoenixJoint58Dataset or phoenix_pixels()')
        encoded['phoenix_pixels'] = torch.stack([s['phoenix_pixels'] for s in samples])
        return encoded
