import torch
from torch_geometric.datasets import ZINC
from torch_geometric.data import InMemoryDataset
from graphgym.register import register_loader
from graphgym.loader_pyg import set_dataset_attr
from deepsnap.dataset import GraphDataset

class ZINCDataset(InMemoryDataset):
    def __init__(self, data_list):
        super(ZINCDataset, self).__init__()
        self.data, self.slices = self.collate(data_list)

def load_dataset_zinc(format, name, dataset_dir):
    if name == 'ZINC':
        if format == 'PyG':
            # Load ZINC splits with subset = True
            dataset_train = ZINC(dataset_dir, subset=True, split='train')
            dataset_val = ZINC(dataset_dir, subset=True, split='val')
            dataset_test = ZINC(dataset_dir, subset=True, split='test')
            
            # Combine individual Data objects
            data_list = [d for d in dataset_train] + [d for d in dataset_val] + [d for d in dataset_test]
            dataset = ZINCDataset(data_list)
            
            # Define split index attributes for loader_pyg.py
            num_train = len(dataset_train)
            num_val = len(dataset_val)
            num_test = len(dataset_test)
            
            train_idx = torch.arange(0, num_train, dtype=torch.long)
            val_idx = torch.arange(num_train, num_train + num_val, dtype=torch.long)
            test_idx = torch.arange(num_train + num_val, num_train + num_val + num_test, dtype=torch.long)
            
            set_dataset_attr(dataset, 'train_graph_index', train_idx, len(train_idx))
            set_dataset_attr(dataset, 'val_graph_index', val_idx, len(val_idx))
            set_dataset_attr(dataset, 'test_graph_index', test_idx, len(test_idx))
            
            return dataset
            
        elif format == 'DeepSNAP' or format == 'nx':
            dataset_train = ZINC(dataset_dir, subset=True, split='train')
            dataset_val = ZINC(dataset_dir, subset=True, split='val')
            dataset_test = ZINC(dataset_dir, subset=True, split='test')
            
            graphs = (GraphDataset.pyg_to_graphs(dataset_train) + 
                      GraphDataset.pyg_to_graphs(dataset_val) + 
                      GraphDataset.pyg_to_graphs(dataset_test))
            return graphs

register_loader('ZINC', load_dataset_zinc)
