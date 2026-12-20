"""Portable dataset-YAML path resolution shared by training and tests."""

from __future__ import annotations

import os


def resolve_dataset_root(data_yaml: str, dataset_root: str) -> str:
    """Resolve a YAML dataset root using the YAML directory as its base."""
    yaml_path = os.path.abspath(os.path.expanduser(os.fspath(data_yaml)))
    root = os.path.expanduser(os.fspath(dataset_root))
    if not os.path.isabs(root):
        root = os.path.join(os.path.dirname(yaml_path), root)
    return os.path.abspath(os.path.normpath(root))


def resolve_dataset_split_path(
    data_yaml: str, dataset_root: str, split_path: str
) -> str:
    """Resolve a train/val/test entry against its normalized dataset root."""
    root = resolve_dataset_root(data_yaml, dataset_root)
    split = os.path.expanduser(os.fspath(split_path))
    if not os.path.isabs(split):
        split = os.path.join(root, split)
    return os.path.abspath(os.path.normpath(split))
