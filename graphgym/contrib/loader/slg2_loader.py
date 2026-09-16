import os
import torch
from torch_geometric.data import InMemoryDataset
from torch_geometric.datasets import ZINC, TUDataset
from graphgym.register import register_loader
from graphgym.loader_pyg import set_dataset_attr
from graphgym.config import cfg
from graphgym.contrib.transform.slg2_transform import L2Transform

class ZINC_SLG2Dataset(InMemoryDataset):
    def __init__(self, root, use_l2=True):
        self.use_l2 = use_l2
        transform = L2Transform() if use_l2 else None
        
        # Make sure parent dir exists
        os.makedirs(root, exist_ok=True)
        super().__init__(root, transform=None, pre_transform=transform)
        
        train_ds = ZINC(root, subset=True, split='train', pre_transform=transform)
        val_ds = ZINC(root, subset=True, split='val', pre_transform=transform)
        test_ds = ZINC(root, subset=True, split='test', pre_transform=transform)
        
        data_list = [d for d in train_ds] + [d for d in val_ds] + [d for d in test_ds]
        self.data, self.slices = self.collate(data_list)
        
        num_train = len(train_ds)
        num_val = len(val_ds)
        num_test = len(test_ds)
        
        train_idx = torch.arange(0, num_train, dtype=torch.long)
        val_idx = torch.arange(num_train, num_train + num_val, dtype=torch.long)
        test_idx = torch.arange(num_train + num_val, num_train + num_val + num_test, dtype=torch.long)
        
        set_dataset_attr(self, 'train_graph_index', train_idx, len(train_idx))
        set_dataset_attr(self, 'val_graph_index', val_idx, len(val_idx))
        set_dataset_attr(self, 'test_graph_index', test_idx, len(test_idx))

class NCI1_SLG2Dataset(InMemoryDataset):
    def __init__(self, root, use_l2=True):
        self.use_l2 = use_l2
        transform = L2Transform() if use_l2 else None
        
        # Make sure parent dir exists
        os.makedirs(root, exist_ok=True)
        super().__init__(root, transform=None, pre_transform=transform)
        
        dataset = TUDataset(root, name='NCI1', pre_transform=transform)
        
        data_list = [d for d in dataset]
        self.data, self.slices = self.collate(data_list)
        
        num_graphs = len(self)
        if cfg.dataset.shuffle_split:
            indices = torch.randperm(num_graphs)
        else:
            indices = torch.arange(num_graphs)
            
        split = cfg.dataset.split
        if len(split) == 2:
            num_train = int(num_graphs * split[0])
            num_val = num_graphs - num_train
            
            train_idx = indices[:num_train]
            val_idx = indices[num_train:]
            test_idx = val_idx
        elif len(split) == 3:
            num_train = int(num_graphs * split[0])
            num_val = int(num_graphs * split[1])
            
            train_idx = indices[:num_train]
            val_idx = indices[num_train:num_train + num_val]
            test_idx = indices[num_train + num_val:]
        else:
            raise ValueError("split must be list/tuple of length 2 or 3")
            
        set_dataset_attr(self, 'train_graph_index', train_idx, len(train_idx))
        set_dataset_attr(self, 'val_graph_index', val_idx, len(val_idx))
        set_dataset_attr(self, 'test_graph_index', test_idx, len(test_idx))

class ENZYMES_SLG2Dataset(InMemoryDataset):
    def __init__(self, root, use_l2=True):
        self.use_l2 = use_l2
        transform = L2Transform() if use_l2 else None
        
        # Make sure parent dir exists
        os.makedirs(root, exist_ok=True)
        super().__init__(root, transform=None, pre_transform=transform)
        
        dataset = TUDataset(root, name='ENZYMES', pre_transform=transform)
        
        data_list = [d for d in dataset]
        self.data, self.slices = self.collate(data_list)
        
        num_graphs = len(self)
        if cfg.dataset.shuffle_split:
            indices = torch.randperm(num_graphs)
        else:
            indices = torch.arange(num_graphs)
            
        split = cfg.dataset.split
        if len(split) == 2:
            num_train = int(num_graphs * split[0])
            num_val = num_graphs - num_train
            
            train_idx = indices[:num_train]
            val_idx = indices[num_train:]
            test_idx = val_idx
        elif len(split) == 3:
            num_train = int(num_graphs * split[0])
            num_val = int(num_graphs * split[1])
            
            train_idx = indices[:num_train]
            val_idx = indices[num_train:num_train + num_val]
            test_idx = indices[num_train + num_val:]
        else:
            raise ValueError("split must be list/tuple of length 2 or 3")
            
        set_dataset_attr(self, 'train_graph_index', train_idx, len(train_idx))
        set_dataset_attr(self, 'val_graph_index', val_idx, len(val_idx))
        set_dataset_attr(self, 'test_graph_index', test_idx, len(test_idx))

def load_dataset_slg2(format, name, dataset_dir):
    dataset_dir = '{}/{}'.format(dataset_dir, name)
    if format == 'PyG':
        if name == 'ZINC_SLG2':
            return ZINC_SLG2Dataset(dataset_dir, use_l2=True)
        elif name == 'ZINC_RAW':
            return ZINC_SLG2Dataset(dataset_dir, use_l2=False)
        elif name == 'NCI1_SLG2':
            return NCI1_SLG2Dataset(dataset_dir, use_l2=True)
        elif name == 'NCI1_RAW':
            return NCI1_SLG2Dataset(dataset_dir, use_l2=False)
        elif name == 'ENZYMES_SLG2':
            return ENZYMES_SLG2Dataset(dataset_dir, use_l2=True)
        elif name == 'ENZYMES_RAW':
            return ENZYMES_SLG2Dataset(dataset_dir, use_l2=False)

register_loader('slg2_loader', load_dataset_slg2)
