"""Dataset wrappers for the local-replacement sparse SLG2 transform."""

import os

import torch
from torch_geometric.data import InMemoryDataset
from torch_geometric.datasets import TUDataset, ZINC

from graphgym.config import cfg
from graphgym.contrib.transform.slg2_sparse_transform import L2SparseLocalTransform
from graphgym.loader_pyg import set_dataset_attr
from graphgym.register import register_loader


def _set_random_tu_splits(dataset):
    num_graphs = len(dataset)
    indices = (
        torch.randperm(num_graphs)
        if cfg.dataset.shuffle_split
        else torch.arange(num_graphs)
    )
    split = cfg.dataset.split
    if len(split) == 2:
        num_train = int(num_graphs * split[0])
        train_idx = indices[:num_train]
        val_idx = indices[num_train:]
        test_idx = val_idx
    elif len(split) == 3:
        num_train = int(num_graphs * split[0])
        num_val = int(num_graphs * split[1])
        train_idx = indices[:num_train]
        val_idx = indices[num_train : num_train + num_val]
        test_idx = indices[num_train + num_val :]
    else:
        raise ValueError("dataset.split must contain two or three values")

    set_dataset_attr(dataset, "train_graph_index", train_idx, len(train_idx))
    set_dataset_attr(dataset, "val_graph_index", val_idx, len(val_idx))
    set_dataset_attr(dataset, "test_graph_index", test_idx, len(test_idx))


class ZINCSparseSLG2Dataset(InMemoryDataset):
    def __init__(self, root):
        os.makedirs(root, exist_ok=True)
        transform = L2SparseLocalTransform()
        super().__init__(root, transform=None, pre_transform=transform)

        train_ds = ZINC(root, subset=True, split="train", pre_transform=transform)
        val_ds = ZINC(root, subset=True, split="val", pre_transform=transform)
        test_ds = ZINC(root, subset=True, split="test", pre_transform=transform)
        self.data, self.slices = self.collate(
            list(train_ds) + list(val_ds) + list(test_ds)
        )

        num_train = len(train_ds)
        num_val = len(val_ds)
        num_test = len(test_ds)
        train_idx = torch.arange(num_train)
        val_idx = torch.arange(num_train, num_train + num_val)
        test_idx = torch.arange(
            num_train + num_val, num_train + num_val + num_test
        )
        set_dataset_attr(self, "train_graph_index", train_idx, len(train_idx))
        set_dataset_attr(self, "val_graph_index", val_idx, len(val_idx))
        set_dataset_attr(self, "test_graph_index", test_idx, len(test_idx))


class TUSparseSLG2Dataset(InMemoryDataset):
    def __init__(self, root, dataset_name):
        os.makedirs(root, exist_ok=True)
        transform = L2SparseLocalTransform()
        super().__init__(root, transform=None, pre_transform=transform)
        source = TUDataset(root, name=dataset_name, pre_transform=transform)
        self.data, self.slices = self.collate(list(source))
        _set_random_tu_splits(self)


def load_dataset_sparse_slg2(format, name, dataset_dir):
    if format != "PyG":
        return None
    root = os.path.join(dataset_dir, name)
    if name == "ZINC_SLG2_SPARSE":
        return ZINCSparseSLG2Dataset(root)
    if name == "NCI1_SLG2_SPARSE":
        return TUSparseSLG2Dataset(root, "NCI1")
    if name == "ENZYMES_SLG2_SPARSE":
        return TUSparseSLG2Dataset(root, "ENZYMES")
    return None


register_loader("slg2_sparse_loader", load_dataset_sparse_slg2)
