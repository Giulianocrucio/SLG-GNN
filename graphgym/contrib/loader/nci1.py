import torch
from torch_geometric.datasets import TUDataset
from graphgym.register import register_loader
from graphgym.loader_pyg import set_dataset_attr
from deepsnap.dataset import GraphDataset
from graphgym.config import cfg

def load_dataset_nci1(format, name, dataset_dir):
    if name == 'NCI1':
        if format == 'PyG':
            # Load TUDataset NCI1
            dataset = TUDataset(dataset_dir, name='NCI1')
            
            # Split dataset using cfg.dataset.split and cfg.dataset.shuffle_split
            num_graphs = len(dataset)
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
                
            # Define split index attributes for loader_pyg.py
            set_dataset_attr(dataset, 'train_graph_index', train_idx, len(train_idx))
            set_dataset_attr(dataset, 'val_graph_index', val_idx, len(val_idx))
            set_dataset_attr(dataset, 'test_graph_index', test_idx, len(test_idx))
            
            return dataset
            
        elif format == 'DeepSNAP' or format == 'nx':
            dataset = TUDataset(dataset_dir, name='NCI1')
            graphs = GraphDataset.pyg_to_graphs(dataset)
            return graphs

register_loader('NCI1', load_dataset_nci1)
