"""Read-only selection of original dataset ordinals; preserves sample identity."""
import numpy as np
from torch.utils.data import Dataset

class IndexedDataset(Dataset):
    def __init__(self, dataset, path, expected_count=None):
        self.dataset=dataset
        self.indices=np.load(path,mmap_mode='r',allow_pickle=False)
        if self.indices.ndim!=1 or self.indices.dtype.kind not in 'iu' or len(self.indices)==0:
            raise ValueError('Expected a nonempty integer index vector')
        if expected_count is not None and len(self.indices)!=expected_count:raise ValueError('Index count mismatch')
        if int(self.indices[0])<0 or int(self.indices[-1])>=len(dataset):raise ValueError('Index bounds mismatch')
        self.index_path=str(path)
    def __len__(self):return len(self.indices)
    def original_index(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        return int(self.indices[index])
    def __getitem__(self,index):return self.dataset[self.original_index(index)]
    def read_raw(self,index,load_image=True):return self.dataset.read_raw(self.original_index(index),load_image)
    def window_identity(self,index):return self.dataset.window_identity(self.original_index(index))
    def reference_keypoints(self,index):return self.dataset.reference_keypoints(self.original_index(index))
    @property
    def shuffle_epoch(self):return self.dataset.shuffle_epoch
    @shuffle_epoch.setter
    def shuffle_epoch(self,value):self.dataset.shuffle_epoch=value
    def __getattr__(self,name):
        if name=='dataset':raise AttributeError(name)
        return getattr(object.__getattribute__(self,'dataset'),name)
    def __getstate__(self):
        # Reopen mmap in spawned workers rather than serializing 1.7 GB of indices.
        state=dict(self.__dict__);state.pop('indices');return state
    def __setstate__(self,state):
        self.__dict__.update(state)
        self.indices=np.load(self.index_path,mmap_mode='r',allow_pickle=False)
