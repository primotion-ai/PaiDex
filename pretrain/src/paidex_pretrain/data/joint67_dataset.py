"""Existing filtered joint58 samples with head9 appended as prediction targets."""
import torch
from .joint58_dataset import Joint58Dataset


class Joint67Dataset(Joint58Dataset):
    action_dim = 67
    head_prediction = True

    def __init__(self,manifest,normalization,config):
        super().__init__(manifest,normalization,config)
        if not self.head_enabled or not config.get('head_motion_target'):
            raise ValueError('Joint67 requires complete cached head targets')
        if self.head_config.get('translation_scale') != .03 or self.head_config.get('rotation_scale') != .1:
            raise ValueError('Head prediction metrics require the prepared 0.03 m / 0.1 rotation scales')

    def __getitem__(self,index):
        sample = super().__getitem__(index)
        head = sample.pop('head_motion')
        sample.pop('head_time')
        sample['action'] = torch.cat((sample['action'],head),dim=-1)
        sample['action_mask'] = torch.cat((sample['action_mask'],torch.ones_like(head,dtype=torch.bool)),dim=-1)
        sample['head_prediction'] = True
        return sample
