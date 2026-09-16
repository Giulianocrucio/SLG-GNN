"""PyG loader for the synthetic substructure-counting benchmarks."""

import hashlib
import os
import tempfile
from pathlib import Path

import torch
from torch_geometric.data import Data, InMemoryDataset, download_url

from graphgym.config import cfg
from graphgym.register import register_loader
from graphgym.contrib.transform.slg2_transform import L2Transform


DATASET_NAME = 'SubstructureCounting'
DATASET_FILES = {'dataset1', 'dataset2'}
SOURCE_REVISION = '83efe64aa59e9132cfc34085d680f39cd4f18324'
SOURCE_URL = (
    'https://raw.githubusercontent.com/leichen2018/'
    'GNN-Substructure-Counting/{}/synthetic/data'.format(SOURCE_REVISION)
)
TASKS = {
    'star',
    'triangle',
    'tailed_triangle',
    'chordal_cycle',
    'attributed_triangle',
}
SOURCE_SHA256 = {
    'dataset1.bin': '7c108a7d2afe97613278ddccdff65700c2e7df3d6384b585571c61648f337c36',
    'dataset1_train.txt': '2bf1ec9d5540e572b43082d4822047505e7fe0cd4d50d5fe213d5707dd934616',
    'dataset1_val.txt': '25633fb4bb4297c70b9b1996ceae0558ac330fa1e7ff63962c646ea00c42b467',
    'dataset1_test.txt': '116321474b9f1a685e1cf0e63101a14da2cef8e8c0e9d88845d2609c7a44e126',
    'dataset2.bin': '4da766210c577d612f3872088e57494a1d4c6819e6d3bd43aae3f4c41bd97840',
    'dataset2_train.txt': '2bf1ec9d5540e572b43082d4822047505e7fe0cd4d50d5fe213d5707dd934616',
    'dataset2_val.txt': '25633fb4bb4297c70b9b1996ceae0558ac330fa1e7ff63962c646ea00c42b467',
    'dataset2_test.txt': '116321474b9f1a685e1cf0e63101a14da2cef8e8c0e9d88845d2609c7a44e126',
}


class SubstructureCountingDataset(InMemoryDataset):
    """In-memory PyG dataset preserving the benchmark's released splits."""

    def __init__(self, data_list):
        super().__init__()
        self.data, self.slices = self.collate(data_list)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _source_files(dataset_file):
    return [
        '{}.bin'.format(dataset_file),
        '{}_train.txt'.format(dataset_file),
        '{}_val.txt'.format(dataset_file),
        '{}_test.txt'.format(dataset_file),
    ]


def _ensure_sources(dataset_dir, dataset_file):
    """Download and verify the selected upstream dataset and split files."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for filename in _source_files(dataset_file):
        target = dataset_dir / filename
        expected = SOURCE_SHA256[filename]
        if target.is_file() and _sha256(target) == expected:
            continue

        with tempfile.TemporaryDirectory(
                prefix='.download-', dir=str(dataset_dir)) as temporary_dir:
            downloaded = Path(download_url(
                '{}/{}'.format(SOURCE_URL, filename),
                temporary_dir,
            ))
            actual = _sha256(downloaded)
            if actual != expected:
                raise RuntimeError(
                    'Checksum mismatch for {}: expected {}, got {}'.format(
                        filename, expected, actual
                    )
                )
            os.replace(str(downloaded), str(target))


def _read_split(path):
    return torch.tensor(
        [int(line) for line in path.read_text(encoding='utf-8').splitlines()],
        dtype=torch.long,
    )


def _convert_sources(dataset_dir, dataset_file, destination):
    """Convert the released DGL archive once into the local PyG payload."""
    os.environ.setdefault('DGLBACKEND', 'pytorch')
    try:
        from dgl.data.utils import load_graphs
    except ImportError as error:
        raise ImportError(
            'DGL is required once to convert the downloaded substructure '
            'dataset. Install the project dependencies and retry.'
        ) from error

    dgl_graphs, labels = load_graphs(
        str(dataset_dir / '{}.bin'.format(dataset_file))
    )
    missing_tasks = TASKS.difference(labels)
    if missing_tasks:
        raise ValueError(
            'Downloaded dataset is missing labels for {}'.format(
                sorted(missing_tasks)
            )
        )

    graphs = []
    for graph in dgl_graphs:
        try:
            source, target = graph.edges(order='eid')
        except TypeError:
            # DGL 0.4, used to create the release, does not consistently
            # expose the ``order`` keyword across all graph classes.
            source, target = graph.edges()
        num_nodes = graph.number_of_nodes()
        parity = torch.arange(num_nodes).remainder(2).float()
        graphs.append({
            'num_nodes': num_nodes,
            'edge_index': torch.stack([source, target]).long(),
            'x_attributed': torch.stack([parity, 1.0 - parity], dim=1),
        })

    payload = {
        'graphs': graphs,
        'labels': {task: labels[task].cpu() for task in TASKS},
        'splits': {
            split: _read_split(dataset_dir / '{}_{}.txt'.format(
                dataset_file, split
            ))
            for split in ('train', 'val', 'test')
        },
    }
    with tempfile.TemporaryDirectory(
            prefix='.convert-', dir=str(dataset_dir)) as temporary_dir:
        temporary_path = Path(temporary_dir) / destination.name
        torch.save(payload, str(temporary_path))
        os.replace(str(temporary_path), str(destination))


def _load_payload(dataset_dir, dataset_file):
    path = dataset_dir / '{}.pt'.format(dataset_file)
    if not path.is_file():
        _ensure_sources(dataset_dir, dataset_file)
        # Another process may have completed the conversion while this process
        # downloaded the source files.
        if not path.is_file():
            _convert_sources(dataset_dir, dataset_file, path)
    return torch.load(str(path), map_location='cpu')


def _set_global_split_index(dataset, name, value):
    """Attach graph-level split metadata without making it per-graph data.

    GraphGym reads these fields from ``dataset.data`` before selecting a
    subset. They must not be added to ``dataset.slices``: current PyG would
    otherwise try to reconstruct the global index tensor for every graph.
    """
    dataset._data[name] = value


def _make_data_list(payload, task, use_l2=False):
    """Convert one cached payload into graph-level PyG Data objects."""
    data_list = []
    labels = payload['labels'][task]
    use_attributed_features = task == 'attributed_triangle'
    l2_transform = L2Transform() if use_l2 else None

    for graph, label in zip(payload['graphs'], labels):
        num_nodes = graph['num_nodes']
        if use_attributed_features:
            x = graph['x_attributed'].clone().float()
        else:
            # The original benchmark supplies one constant node feature for
            # each unattributed task. GCN does not require edge attributes.
            x = torch.ones((num_nodes, 1), dtype=torch.float)

        data = Data(
            x=x,
            edge_index=graph['edge_index'].clone().long(),
            edge_attr=torch.ones(
                (graph['edge_index'].size(1), 1), dtype=torch.float),
            y=label.reshape(1).float(),
            num_nodes=num_nodes,
        )
        data_list.append(l2_transform(data) if l2_transform is not None else data)
    return data_list


def load_dataset_substructure_counting(format, name, dataset_dir):
    """Download, convert, and load a selected dataset/task pair."""
    if name != DATASET_NAME:
        return None
    if format != 'PyG':
        raise ValueError(f'{DATASET_NAME} requires dataset.format: PyG')

    dataset_file = cfg.dataset.substructure_dataset
    task = cfg.dataset.substructure_task
    if dataset_file not in DATASET_FILES:
        raise ValueError(
            f'Unknown substructure dataset {dataset_file!r}; '
            f'choose one of {sorted(DATASET_FILES)}.'
        )
    if task not in TASKS:
        raise ValueError(
            f'Unknown substructure task {task!r}; choose one of {sorted(TASKS)}.'
        )

    payload = _load_payload(Path(dataset_dir), dataset_file)
    dataset = SubstructureCountingDataset(_make_data_list(
        payload, task, use_l2=cfg.dataset.substructure_use_l2))
    for split_name, graph_indices in payload['splits'].items():
        _set_global_split_index(
            dataset,
            f'{split_name}_graph_index',
            graph_indices.clone().long(),
        )
    return dataset


register_loader('substructure_counting', load_dataset_substructure_counting)
