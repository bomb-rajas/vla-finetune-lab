"""Batch collation for ChunkDataset items: tensors are stacked, `task` stays a list of str."""

from torch.utils.data import default_collate

collate = default_collate
