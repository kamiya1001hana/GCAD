import open3d as o3d
from pathlib import Path
import numpy as np
import random
from dataset.base import DatasetSpec as DS
from dataset.base import RandomSafeDataset
from dataset.transforms import ComposedTransforms
import os


class SyntheticRoomDataset(RandomSafeDataset):
    def __init__(self, base_path, room_list, spec, split,
                 transforms=None, random_seed=0, hparams=None,
                 skip_on_error=False, normalize=False, **kwargs):
        if isinstance(random_seed, str):
            super().__init__(0, True, skip_on_error)
        else:
            super().__init__(random_seed, False, skip_on_error)

        self.skip_on_error = skip_on_error
        self.split = split
        self.normalize = normalize  # 新增 normalize 参数
        self.spec = self.sanitize_specs(spec, [DS.SHAPE_NAME, DS.INPUT_PC, DS.TARGET_NORMAL,
                                               DS.GT_DENSE_PC, DS.GT_DENSE_NORMAL])
        self.transforms = ComposedTransforms(transforms)
        self.base_path = Path(base_path)
        self.room_list = room_list
        self.hparams = hparams

        # 加载所有索引文件
        # self.all_items = []
        # for room in self.room_list:
        #     room_path = self.base_path / room
        #     for subdir in sorted(os.listdir(room_path)):
        #         subdir_path = room_path / subdir
        #         if (subdir_path / "pointcloud0.ply").exists() or (subdir_path / "pointcloud").exists():
        #             self.all_items.append(f"{room}/{subdir}")
        # 新逻辑：根据split读取list文件
        self.all_items = []
        for room in self.room_list:
            room_path = self.base_path / room
            list_file = room_path / f"{self.split}.lst"
            assert list_file.exists(), f"List file not found: {list_file}"
            with open(list_file, "r") as f:
                subdirs = [line.strip() for line in f if line.strip()]
            for subdir in subdirs:
                subdir_path = room_path / subdir
                if (subdir_path / "pointcloud0.ply").exists() or (subdir_path / "pointcloud").exists():
                    self.all_items.append(f"{room}/{subdir}")


    def __len__(self):
        return len(self.all_items)

    def get_name(self):
        return f"synthetic-room-{self.split}"

    def get_short_name(self):
        return "synthetic-room"

    def _get_item(self, data_id, rng):
        item_str = self.all_items[data_id]
        room_name, obj_id = item_str.split('/')
        base_folder = self.base_path / room_name / obj_id
        data = {}

        if DS.SHAPE_NAME in self.spec:
            data[DS.SHAPE_NAME] = f"{room_name}/{obj_id}"

        # 加载输入点云
        if DS.INPUT_PC in self.spec or DS.TARGET_NORMAL in self.spec:
            pc_files = list((base_folder / "pointcloud").glob("*.npz"))
            assert len(pc_files) > 0, f"No pointcloud npz in {base_folder}"
            selected = rng.choice(pc_files)
            arr = np.load(selected)
            pts = arr["points"].astype(np.float32)
            normals = arr["normals"].astype(np.float32)
            if self.normalize:
                pts = self.normalize_points(pts, scale_factor=0.1)
            data[DS.INPUT_PC] = pts
            data[DS.TARGET_NORMAL] = normals

        # 加载 GT 点云（points_iou）
        if DS.GT_DENSE_PC in self.spec:
            iou_files = list((base_folder / "pointcloud").glob("*.npz"))
            if len(iou_files) > 0:
                selected = rng.choice(iou_files)
                arr = np.load(selected)
                pts = arr["points"].astype(np.float32)
                if self.normalize:
                    pts = self.normalize_points(pts, scale_factor=0.1)
                data[DS.GT_DENSE_PC] = pts
                if "normals" in arr and DS.GT_DENSE_NORMAL in self.spec:
                    data[DS.GT_DENSE_NORMAL] = arr["normals"].astype(np.float32)
                elif DS.GT_DENSE_NORMAL in self.spec:
                    data[DS.GT_DENSE_NORMAL] = np.zeros_like(arr["points"], dtype=np.float32)

        if self.transforms is not None:
            data = self.transforms(data, rng)
        # print(f"[DEBUG] Loaded keys for {room_name}/{obj_id}: {list(data.keys())}")


        return data
