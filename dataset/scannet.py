import os
import torch
import numpy as np
from pathlib import Path
from dataset.base import RandomSafeDataset, DatasetSpec as DS
from dataset.transforms import ComposedTransforms


class ScanNetDataset(RandomSafeDataset):
    def __init__(self, base_path, split, spec=None, transforms=None, random_seed=0, custom_name="scannet", **kwargs):
        super().__init__(random_seed, random_seed == "fixed")
        self.split = split
        self.spec = self.sanitize_specs(
            spec, [DS.SHAPE_NAME, DS.INPUT_PC, DS.TARGET_NORMAL, DS.INPUT_COLOR, DS.GT_DENSE_PC, DS.GT_DENSE_NORMAL])
        self.transforms = ComposedTransforms(transforms)
        self.custom_name = custom_name

        self.base_path = Path(base_path) / split
        assert self.base_path.exists(), f"Split path not found: {self.base_path}"

        all_files = sorted(self.base_path.glob("*.pth"))
        valid_files = []

        # print(f"[INFO] Checking {len(all_files)} files for non-empty point clouds...")
        for f in all_files:
            raw = torch.load(f)
            if "xyz" in raw and raw["xyz"].shape[0] > 0:
                valid_files.append(f)
            else:
                print(f"[WARNING] Skipping empty or invalid file: {f}")

        self.files = valid_files
        assert len(self.files) > 0, "No valid files found!"
        # print(f"[DEBUG] ScanNetDataset initialized with {len(self.files)} valid files.")

    def __len__(self):
        return len(self.files)

    def get_name(self):
        return f"{self.custom_name}-{self.split}"

    def get_short_name(self):
        return self.custom_name

    def _get_item(self, data_id, rng):
        
        file_path = self.files[data_id]
        raw = torch.load(file_path)
    
        data = {}
        xyz = raw['xyz'].astype(np.float32)
        normal = raw['normal'].astype(np.float32)
        color = raw['rgb'].astype(np.float32) / 255.0

        if DS.SHAPE_NAME in self.spec:
            data[DS.SHAPE_NAME] = file_path.stem
        if DS.INPUT_PC in self.spec:
            data[DS.INPUT_PC] = xyz
        if DS.TARGET_NORMAL in self.spec:
            data[DS.TARGET_NORMAL] = normal
        if DS.INPUT_COLOR in self.spec:
            data[DS.INPUT_COLOR] = color
        if DS.GT_DENSE_PC in self.spec:
            data[DS.GT_DENSE_PC] = xyz
        if DS.GT_DENSE_NORMAL in self.spec:
            data[DS.GT_DENSE_NORMAL] = normal

        if self.transforms:
            data = self.transforms(data, rng)

        return data
