import torch
from torch_geometric.datasets import TUDataset
import torch_geometric.transforms as T
from graphgym.register import register_loader
from graphgym.loader_pyg import set_dataset_attr
from graphgym.config import cfg

def load_dataset_tu(format, name, dataset_dir):
    if name.startswith('TU_'):
        if format == 'PyG':
            tu_name = name[3:]
            dataset_dir = '{}/{}'.format(dataset_dir, name)
            if tu_name == 'IMDB':
                tu_name = 'IMDB-MULTI'
                dataset = TUDataset(dataset_dir, tu_name, transform=T.Constant())
            else:
                dataset = TUDataset(dataset_dir, tu_name)
            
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

register_loader('TU_datasets', load_dataset_tu)
