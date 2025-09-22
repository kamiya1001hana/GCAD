# Copyright (c) 2023, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
#
# NVIDIA CORPORATION & AFFILIATES and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION & AFFILIATES is strictly prohibited.

"""
This file is part of the Zeus deep learning library.
    base_model.py provides a BaseModel to be inherited for implementing different models.
"""
import zeus

import functools
import gc
import importlib
import inspect
import pickle
import shutil
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Mapping, Any, Optional
from datetime import datetime

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import omegaconf.errors
import open3d as o3d
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pycg import exp, image
from pycg.exp import AverageMeter
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from diff_utils.pointnet.dgcnn import DGCNN
from diff_utils.pointnet.pointnet_base import PointNetBase
import torch.nn as nn
import torch.nn.functional as F



exp.global_var_manager.register_variable('skip_backward', False)


def lambda_lr_wrapper(it, lr_config, batch_size):
    """ Outside to make DDP happy """
    return max(
        lr_config['decay_mult'] ** (int(it * batch_size / lr_config['decay_step'])),
        lr_config['clip'] / lr_config['init'])


class BaseModel(pl.LightningModule):
    def __init__(self, hparams):
        super().__init__()
        self.save_hyperparameters(hparams)
        self.best_metrics = AverageMeter()

        # For recording test information
        # step -> log_name -> log_value (list of ordered-dict)
        self.test_logged_values = []
        self.record_folder = None
        self.record_headers = []
        self.record_data_cache = {}
        self.last_test_valid = False

        # Track the number of OOMs.
        self.num_oom = 0

    @staticmethod
    def load_module(spec_path, weight_path=None, overwrite_config=None):
        """
        Load a module given spec_path
        :param spec_path: Path to a model yaml file or ckpt. If is a ckpt file, then weight will also be loaded.
        :param weight_path: Path to the model weight. If explicitly set to 'NO_LOAD', then even if ckpt is provided to
            spec_path, no weights will be loaded into the model.
        :param overwrite_config: argparse.Namespace object, if you want to overwrite the original config.
        :return: the module class, possibly with weight loaded.
        """
        if spec_path is not None:
            spec_path = Path(spec_path)
            if spec_path.suffix == ".ckpt":
                # Boil down spec path using glob.
                import glob2
                possible_paths = glob2.glob(str(spec_path))
                if len(possible_paths) == 1:
                    spec_path = Path(possible_paths[0])
                else:
                    raise AssertionError
                config_yaml_path = spec_path.parent.parent / "hparams.yaml"
                if weight_path == "NO_LOAD":
                    weight_path = None
                elif weight_path is None:
                    weight_path = spec_path
            elif spec_path.suffix == ".yaml":
                config_yaml_path = spec_path
            else:
                raise NotImplementedError

            config_args = exp.parse_config_yaml(config_yaml_path, overwrite_config, override=False)
        else:
            config_args = overwrite_config

        if "model" not in config_args.keys():
            print("No model found.")
            return None

        basis_net_module = importlib.import_module("models." + config_args.model).Model

        if weight_path is not None:
            net_module = basis_net_module.load_from_checkpoint(weight_path, hparams=config_args)
        else:
            net_module = basis_net_module(config_args)

        return net_module

    @property
    def logger_type(self):
        logger = self.trainer.logger
        if logger is None:
            return 'none'
        elif 'Wandb' in type(logger).__name__:
            return 'wandb'
        else:
            return 'tb'

    def get_dataset_spec(self):
        raise NotImplementedError

    def get_collate_fn(self):
        raise NotImplementedError

    def get_hparams_metrics(self):
        raise NotImplementedError

    def train_val_step(self, *args, **kwargs):
        raise NotImplementedError

    def training_step(self, *args, **kwargs):
        try:
            return self.train_val_step(is_val=False, *args, **kwargs)
        except RuntimeError:
            # Compare to post-mortem, this would allow training to continue...
            exp.logger.warning(f"Training-step Runtime Error. Skipping.")
            traceback.print_exc()
            gc.collect()
            torch.cuda.empty_cache()
            self.num_oom += 1.0
            self.log("num_oom", self.num_oom)
            return None

    def validation_step(self, *args, **kwargs):
        try:
            return self.train_val_step(is_val=True, *args, **kwargs)
        except RuntimeError:
            # Compare to post-mortem, this would allow training to continue...
            exp.logger.warning(f"Validation-step Runtime Error. Skipping.")
            traceback.print_exc()
            gc.collect()
            torch.cuda.empty_cache()
            self.num_oom += 1.0
            self.log("num_oom", self.num_oom)
            return None

    def on_before_overfit(self, batch):
        pass

    def tprint(self, *args):
        torch.set_printoptions(sci_mode=False, linewidth=200)
        if self.trainer is None or self.trainer.testing:
            print(*args)
        torch.set_printoptions(profile="default")

    def configure_optimizers(self):
        """
        Some comments the optimizers and schedulers.
            Usually just try SGD and Adam(W) will be fine, the latter of which does not depend too much on the
        learning rate. Other (RMSProp, AdaGrad, AdaDelta are bad).
            For schedulers, we use an approximation of exponential decay. Other strategies like polynomial or inverse
        square root are just alike, so we don't need to try them.
        """
        lr_config = self.hparams.learning_rate
        if self.hparams.optimizer == 'SGD':
            optimizer = torch.optim.SGD(self.parameters(), lr=lr_config['init'], momentum=0.9,
                                        weight_decay=self.hparams.weight_decay)
        elif self.hparams.optimizer == 'Adam':
            # AdamW corrects the bad weight dacay implementation in Adam.
            # AMSGrad also do some corrections to the original Adam.
            # The learning rate here is the maximum rate we can reach for each parameter.
            optimizer = torch.optim.AdamW(self.parameters(), lr=lr_config['init'],
                                          weight_decay=self.hparams.weight_decay, amsgrad=True)
        else:
            raise NotImplementedError

        scheduler = LambdaLR(optimizer,
                             lr_lambda=functools.partial(
                                 lambda_lr_wrapper, lr_config=lr_config, batch_size=self.hparams.batch_size))
        return [optimizer], [{'scheduler': scheduler, 'interval': 'step'}]

    def on_train_batch_start(self, batch: Any, batch_idx: int):
        exp.global_var_manager.set('skip_backward', False)

    def on_after_backward(self):
        # You can do gradient checking and clipping here. Directly on the models.
        # ... Haven't check what will happen for DDP though...
        if exp.global_var_manager.get('skip_backward'):
            exp.logger.info("Skip backward is enabled. This step won't affect the model.")
            for p in filter(lambda p: p.grad is not None, self.parameters()):
                p.grad.data.zero_()
            exp.global_var_manager.set('skip_backward', False)
            return

        # The following inspections can be added to logger by using --track_grad_norm 2.0
        grad_clip_val = self.hparams.get('grad_clip', 1000.)

        if grad_clip_val == "inspect":
            from pytorch_lightning.utilities.grads import grad_norm
            grad_dict = grad_norm(self, 'inf')      # Get the maximum absolute value.
            print(grad_dict)
            grad_clip_val = 1000.

        # torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=grad_clip_val)
        torch.nn.utils.clip_grad_value_(self.parameters(), clip_value=grad_clip_val)

        # If detect nan values, then this step is skipped
        has_nan_value_cnt = 0
        for p in filter(lambda p: p.grad is not None, self.parameters()):
            if torch.any(p.grad.data != p.grad.data):
                has_nan_value_cnt += 1
        if has_nan_value_cnt > 0:
            exp.logger.warning(f"{has_nan_value_cnt} parameters get nan-gradient -- this step will be skipped.")
            for p in filter(lambda p: p.grad is not None, self.parameters()):
                p.grad.data.zero_()

    def on_fit_start(self):
        if self.trainer.logger is None:
            return
        if self.logger_type == 'tb':
            from torch.utils.tensorboard.summary import hparams

            writer = self.trainer.logger.experiment._get_file_writer()
            if writer is not None:
                hparams_metrics = {}
                for metric_name, should_add_best in self.get_hparams_metrics():
                    hparams_metrics[metric_name] = 0.0
                    hparams_metrics[f'best/{metric_name}'] = 0.0
                # from pytorch_lightning.utilities.logger import _convert_params, _flatten_dict
                # 安全展开 OmegaConf 类型为普通 Python dict，并展开嵌套
                from omegaconf import OmegaConf

                def flatten_dict(d, parent_key='', sep='/'):
                    items = []
                    for k, v in d.items():
                        new_key = f"{parent_key}{sep}{k}" if parent_key else k
                        if isinstance(v, dict):
                            items.extend(flatten_dict(v, new_key, sep=sep).items())
                        else:
                            items.append((new_key, v))
                    return dict(items)

                hparams_dict = OmegaConf.to_container(self.hparams, resolve=True)  # → Python dict
                hparams_dict = flatten_dict(hparams_dict)  # → 展平


                # hparams_dict = _convert_params(self.hparams)
                # hparams_dict = _flatten_dict(hparams_dict)
                hparams_dict = self.trainer.logger._sanitize_params(hparams_dict)
                exp, ssi, sei = hparams(hparams_dict, hparams_metrics)
                writer.add_summary(exp)
                writer.add_summary(ssi)
                writer.add_summary(sei)
                # Note: only the name of the metrics, instead of their values (0.0) will be written.

    def on_validation_epoch_end(self):
        if not self.trainer.sanity_checking:
            logged_metrics = self.trainer.callback_metrics
            for metric_name, should_add_best in self.get_hparams_metrics():
                if should_add_best and metric_name in logged_metrics.keys():
                    self.best_metrics.append_loss({metric_name: logged_metrics[metric_name].item()})
                    # metric in hparams in tensorboard will automatically update according to added scalars.
                    #   so we do not need to manually update hyperparams.
                    self.log(f'best/{metric_name}', np.min(self.best_metrics.loss_dict[metric_name]))

    def log(self, name: str, value: Any, *args, **kwargs):
        """
            Override PL's default log function, to better support test-time or overfit-time no-logger logging
        (using various types including string).
        """
        # For overfitting, we leave the log to the log_dict monkey_patch.
        if isinstance(self.trainer, omegaconf.dictconfig.DictConfig):
            return
        if self.trainer.testing:
            if name == 'batch-idx':
                self.test_logged_values.append(OrderedDict([(name, value)]))
            else:
                if isinstance(value, torch.Tensor):
                    value = value.item()
                self.test_logged_values[-1][name] = value
        else:
            super().log(name=name, value=value, *args, **kwargs)

    def log_dict_prefix(
        self,
        prefix: str,
        dictionary: Mapping[str, Any],
        prog_bar: bool = False,
        logger: bool = True,
        on_step: Optional[bool] = None,
        on_epoch: Optional[bool] = None
    ):
        """
        This overrides fixes if dict key is not a string...
        """
        dictionary = {
            prefix + "/" + str(k): v for k, v in dictionary.items()
        }
        self.log_dict(dictionary=dictionary,
                      prog_bar=prog_bar,
                      logger=logger, on_step=on_step, on_epoch=on_epoch)

    def log_image(self, name: str, img: np.ndarray):
        if self.trainer.logger is not None:
            if self.logger_type == 'tb':
                if img.shape[2] <= 4:
                    # WHC -> CWH
                    img = np.transpose(img, (2, 0, 1))
                self.trainer.logger.experiment.add_image(name, img, self.trainer.global_step)
            elif self.logger_type == 'wandb':
                self.trainer.logger.log_image(key=name, images=[img])

    def log_plot(self, name: str, fig: matplotlib.figure.Figure, close: bool = True):
        img = image.from_mplot(fig, close)
        self.log_image(name, img)
        if close:
            plt.close(fig)

    def log_geometry(self, name: str, geom, draw_color: bool = False):
        if self.trainer.logger is None:
            return
        if isinstance(geom, o3d.geometry.TriangleMesh):
            try:
                from pycg import render
                mv_img = render.multiview_image(
                    [geom], viewport_shading='LIT' if draw_color else 'NORMAL', backend='filament')
                self.log_image("mesh" + name, mv_img)
            except Exception:
                exp.logger.warning("Not able to render mesh during training.")
        else:
            raise NotImplementedError

    def test_log_data(self, data_dict: dict):
        # Output artifact data only when there is no focus.
        if self.record_folder is None or self.hparams.focus == "none":
            return
        self.record_data_cache.update(data_dict)

    def get_dataset_short_name(self):
        # Used for identify, e.g., camera paths.
        try:
            return self.trainer.test_dataloaders[0].dataset.get_short_name()
        except omegaconf.errors.ConfigAttributeError:
            return self.trainer.dataset_short_name

    def on_test_start(self):
        if self.hparams.get('record', None) is not None:
            test_set_name = self.trainer.test_dataloaders[0].dataset.get_name()
            if len(self.hparams.record) == 0:
                model_name = inspect.getfile(self.__class__).split('/')[-1].split('.py')[0]
                cur_time = datetime.now().strftime("%b%d-%X")
                save_folder_name = f"{cur_time}-{model_name}"
            else:
                save_folder_name = self.hparams.record[0]
            self.record_folder = Path(zeus.config.test_path) / test_set_name / save_folder_name
            exp.mkdir_confirm(self.record_folder)
            exp.logger.info(f"Records will be saved at {self.record_folder}")
            with (self.record_folder / "hparams.yaml").open('w') as f:
                # yaml.dump(dict(self.hparams), f)
                OmegaConf.save(self.hparams, f)
            shutil.copy(f"models/{self.hparams.model.replace('.', '/')}.py", self.record_folder / "model.py")

        # Monkey-patch s.t. we can specify one batch to run on.
        if self.hparams.focus != "none":
            old_test_step = self.test_step
            def focus_test_step(batch, batch_idx):
                self.last_test_valid = False
                if self.hparams.focus != "all":
                    if self.hparams.focus[0] == "g":    # greater than
                        if batch_idx <= int(self.hparams.focus[1:]):
                            return
                    elif self.hparams.focus[0] == "l":  # less than
                        if batch_idx >= int(self.hparams.focus[1:]):
                            return
                    elif ',' in self.hparams.focus:
                        focus_ids = [int(t) for t in self.hparams.focus.split(',')]
                        if batch_idx not in focus_ids:
                            return
                    else:
                        if batch_idx != int(self.hparams.focus):
                            return
                old_test_step(batch, batch_idx)
                self.last_test_valid = True

            self.test_step = focus_test_step
        else:
            self.last_test_valid = True

    def print_test_logs(self):
        sample_log = self.test_logged_values[0]
        headers = list(sample_log.keys())
        headers.remove('batch-idx')
        print("Test logs:")
        for h in headers:
            header_values = [t[h] for t in self.test_logged_values if h in t]
            print(h, f"({len(header_values)})",
                  np.mean(header_values) if isinstance(header_values[0], float) else "NOT-NUMERIC")

    # Defines special data that requires separate folder to save
    TEST_SPECIAL_META = {
        o3d.geometry.TriangleMesh: ["ply", o3d.io.write_triangle_mesh],
        o3d.geometry.PointCloud: ["ply", o3d.io.write_point_cloud],
        dict: ["pth", lambda f, data: torch.save(data, f)],
        np.ndarray: ["npy", np.save]
    }

    def on_test_batch_start(self, batch: Any, batch_idx: int, dataloader_idx: int):
        self.log('batch-idx', batch_idx)

    def on_test_batch_end(self, outputs, batch, batch_idx, dataloader_idx):
        if not self.last_test_valid:
            return

        if self.record_folder is not None:
            # If has valid log
            if len(self.test_logged_values) > 0 and self.test_logged_values[-1]['batch-idx'] == batch_idx:
                cur_log = self.test_logged_values[-1]
                csv_path = self.record_folder / "result.csv"
                if len(self.record_headers) == 0:
                    self.record_headers = list(cur_log.keys())
                    self.record_headers.remove('batch-idx')
                    self.record_headers.insert(0, 'batch-idx')
                    with csv_path.open('w') as f:
                        f.write(",".join(self.record_headers) + "\n")
                with csv_path.open('a') as f:
                    # Cur log can be of other type:
                    value_list = []
                    for t in self.record_headers:
                        if t in cur_log.keys():
                            cur_log_t = cur_log[t]
                            value_list.append(str(cur_log_t))
                        else:
                            value_list.append("-")
                    f.write(",".join(value_list) + "\n")

            # Write output data if any.
            if len(self.record_data_cache) > 0:

                pkl_data = {k: v for k, v in self.record_data_cache.items()
                            if type(v) not in self.TEST_SPECIAL_META.keys()}
                special_data = {k: v for k, v in self.record_data_cache.items() if k not in pkl_data.keys()}

                for k, v in special_data.items():
                    (self.record_folder / k).mkdir(exist_ok=True, parents=True)
                    suffix, write_f = self.TEST_SPECIAL_META[type(v)]
                    write_f(str(self.record_folder / k / f"{batch_idx:06d}.{suffix}"), v)

                if len(pkl_data) > 0:
                    (self.record_folder / "test_log_data").mkdir(exist_ok=True, parents=True)

                    def convert_tensor(obj):
                        if isinstance(obj, tuple):
                            return tuple(map(convert_tensor, obj))
                        if isinstance(obj, list):
                            return list(map(convert_tensor, obj))
                        if isinstance(obj, dict):
                            return dict(map(convert_tensor, obj.items()))
                        if isinstance(obj, torch.Tensor):
                            return obj.detach().cpu().numpy()
                        return obj

                    try:
                        res = convert_tensor(pkl_data)
                    finally:
                        convert_tensor = None

                    with (self.record_folder / "test_log_data" / f"{batch_idx:06d}.pkl").open("wb") as f:
                        pickle.dump(res, f)

        self.record_data_cache = {}

    def dp_scatter(self, inputs, target_gpus, dim=0):
        """
        Define how dp scatter a batch of data. This only takes effect when using multiple GPUs.
        """
        from torch.nn.parallel.scatter_gather import scatter
        return scatter(inputs, target_gpus, dim)

    def _determine_batch_size(self):
        raise NotImplementedError

    def train_dataloader(self):
        # Note:
        import dataset
        train_set = dataset.build_dataset(
            self.hparams.train_dataset, self.get_dataset_spec(), self.hparams, self.hparams.train_kwargs)
        torch.manual_seed(0)
        return DataLoader(train_set, batch_size=self.hparams.batch_size // self.trainer.world_size, shuffle=True,
                          num_workers=self.hparams.train_val_num_workers, collate_fn=self.get_collate_fn())

    def val_dataloader(self):
        import dataset
        val_set = dataset.build_dataset(
            self.hparams.val_dataset, self.get_dataset_spec(), self.hparams, self.hparams.val_kwargs)
        return DataLoader(val_set, batch_size=self.hparams.batch_size // self.trainer.world_size, shuffle=False,
                          num_workers=self.hparams.train_val_num_workers, collate_fn=self.get_collate_fn())

    def test_dataloader(self):
        import dataset
        # kwargs = dict(self.hparams.test_kwargs)   # 拷贝一份
        # kwargs["split"] = "val"                   # 强制改split
        # print("[DEBUG] Final test split =", kwargs["split"])
        test_set = dataset.build_dataset(
            self.hparams.test_dataset, self.get_dataset_spec(), self.hparams, self.hparams.test_kwargs)
        if self.hparams.test_set_shuffle:
            torch.manual_seed(0)
        return DataLoader(test_set, batch_size=self.hparams.batch_size // self.trainer.world_size,
                          shuffle=self.hparams.test_set_shuffle,
                          num_workers=self.hparams.test_num_workers, collate_fn=self.get_collate_fn())
    

class AttentionBlock(nn.Module):
    def __init__(self, embed_dim=32, num_heads=8, num_groups=16):
     
        """
        初始化 AttentionBlock
        :param embed_dim: 输入/输出特征的维度
        :param num_heads: 注意力头的数量
        """
        super(AttentionBlock, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        # 定义多头注意力
        self.attention = nn.MultiheadAttention(embed_dim, num_heads)
        
        # 定义GroupNorm
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=embed_dim)
        
        # 定义线性调整层（如果需要调整维度）
        self.linear_adjust = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        """
        前向传播
        :param x: 输入张量，形状为 (seq_len, embed_dim)
        :return: 输出张量，形状为 (seq_len, embed_dim)
        """
        # 检查输入维度
        # assert x.dim() == 2, "Input must be 2D tensor with shape (seq_len, embed_dim)"
        assert x.dim() == 3, "Input must be 3D tensor with shape (seq_len, batch_size, embed_dim)"
        
        # # 增加 batch 维度并准备输入
        # x = x.unsqueeze(1)  # (seq_len, embed_dim) -> (seq_len, 1, embed_dim)
        # x = x.permute(1, 0, 2)  # 调整为 (1, seq_len, embed_dim)
        
        # 多头注意力机制
        x = x.permute(1, 0, 2) 
        attn_output, _ = self.attention(x, x, x)  
        
        attn_output = attn_output.permute(1, 2, 0) 
        
        attn_output = self.group_norm(attn_output)  # [1024,100]
        attn_output = attn_output.view(-1, attn_output.size(-1))
        self.linear_adjust = nn.Linear(attn_output.size(-1), 32)  # 映射到 32 
  
        return attn_output


class FusionAttention(nn.Module):
    def __init__(self, input_dim, output_dim=32, num_heads=4):
        """
        适用于 Fusion 阶段的 Cross-Attention 机制
        :param input_dim: 扩散后的特征维度 (128D)
        :param output_dim: 融合后的目标特征维度 (32D)
        :param num_heads: 注意力头数 (默认 4)
        """
        super(FusionAttention, self).__init__()
        
        # 线性层将 128D 映射到 32D
        self.q_proj = nn.Linear(output_dim, output_dim)  # Query 维度不变 (32D)
        self.k_proj = nn.Linear(input_dim, output_dim)   # Key 从 128D 降维到 32D
        self.v_proj = nn.Linear(input_dim, output_dim)   # Value 从 128D 降维到 32D

        # 多头交叉注意力
        self.attention = nn.MultiheadAttention(embed_dim=output_dim, num_heads=num_heads)

        # 归一化
        self.norm = nn.LayerNorm(output_dim)
        self.gate_mlp = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim),
            nn.Sigmoid()
        )

        # 最终的线性映射，确保特征对齐
        self.out_proj = nn.Linear(output_dim, output_dim)

    def forward(self, x_128, x_32, region_score=None):
        """
        :param x_128: 来自 Diffusion 的特征 (batch, seq_len, 128)
        :param x_32: 原始融合特征 (batch, seq_len, 32)
        :return: 融合后的特征 (batch, seq_len, 32)
        """
        # 计算 QKV
        Q = self.q_proj(x_32)  # (batch, seq_len, 32)
        K = self.k_proj(x_128)  # (batch, seq_len, 32)
        V = self.v_proj(x_128)  # (batch, seq_len, 32)

        # 计算 Cross-Attention
        attn_output, _ = self.attention(Q, K, V)  # (batch, seq_len, 32)
        # 构造门控值 gate ∈ [0,1]
        concat_feat = torch.cat([attn_output, x_32], dim=-1)  # (B, N, 64)
        gate = self.gate_mlp(concat_feat)  # (B, N, 32)

        # 区域感知权重调整
        if region_score is not None:
            if region_score.dim() == 2:
                region_score = region_score.unsqueeze(-1)  # (B, N, 1)
            region_score = region_score.expand_as(attn_output)  # (B, N, 32)
        else:
            region_score = torch.ones_like(attn_output)  # 默认全置信

        # 归一化
        # attn_output = self.norm(attn_output + x_32)  # 残差连接
        fused = region_score * (gate * attn_output + (1 - gate) * x_32) + (1 - region_score) * x_32
        
        # 输出
        return self.out_proj(fused)  # (batch, seq_len, 32)


# ########Attention#######

class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim)
        )
        self.shortcut = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        
    def forward(self, x):
        # x = x.view(x.size(0s), -1)
        return F.leaky_relu(self.block(x) + self.shortcut(x), 0.2)
    



class CrossFeatureGuidance(nn.Module):
    """交叉特征引导模块（局部特征增强版）"""
    def __init__(self, global_dim, local_dim, hidden_dim):
        super().__init__()
        
        # 全局->局部投影（简化投影层）
        self.global_proj = nn.Linear(global_dim, hidden_dim)
        
        # 局部特征强化分支
        self.local_enhance = nn.Sequential(
            nn.Linear(local_dim, hidden_dim*2),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim*2, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # 基于局部特征的门控生成
        self.gate_gen = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim//2, 1),
            nn.Sigmoid()
        )

    def forward(self, global_context, local_feat):
        # 投影处理
        global_proj = F.leaky_relu(self.global_proj(global_context), 0.2)  # [B, H]
        enhanced_local = self.local_enhance(local_feat)  # [M, H]
        
        # 生成空间注意力（仅基于局部特征）
        spatial_attn = self.gate_gen(enhanced_local)  # [M, 1]
        
        # 全局上下文加权（通过广播机制）
        weighted_global = global_proj.unsqueeze(0) * spatial_attn  # [M, H]
        
        # 残差连接强化局部
        return enhanced_local + weighted_global  # [M, H]

class FeatureGatingUnit(nn.Module):
    """动态特征门控（局部特征优化版）"""
    def __init__(self, dim):
        super().__init__()
        # 门控生成使用深度可分离卷积提升局部感知
        self.gate = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LeakyReLU(0.2),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )
        # 使用GroupNorm保持特征独立性
        self.norm = nn.GroupNorm(num_groups=8, num_channels=dim)
        
    def forward(self, x):
        # 残差连接保留原始特征
        return x + self.norm(x) * self.gate(x)  # [M, D]
    
class RegionScoringModule(nn.Module):
    def __init__(self,feat_dim=32, hidden_dim=256, num_points=None, K=3):
        super(RegionScoringModule, self).__init__()
        
        self.pointnet = PointNetBase(num_points=num_points, K=K)
        # self.dgcnn=DGCNN(emb_dims=512)
       
      

        # 双向特征交互模块
        self.cross_attn = CrossFeatureGuidance(
            global_dim=1024, 
            local_dim=feat_dim,
            hidden_dim=128
        )
        
        
        self.dynamic_fusion = nn.Sequential(
            nn.Linear(feat_dim+128, hidden_dim),  # 合并坐标特征
            FeatureGatingUnit(hidden_dim),
            nn.Linear(hidden_dim, feat_dim)
        )
        self.score_net = nn.Sequential(
            ResidualBlock(feat_dim , hidden_dim),
            # SpatialAttention(hidden_dim),
            ResidualBlock(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, input_xyz,feat):  
        # print(input_xyz.shape)
        # input_xyz = input_xyz.unsqueeze(0).repeat(32, 1, 1)
        
        input_xyz = input_xyz.unsqueeze(0)
        
        # 使用 PointNet 提取全局特征
        global_feature, _, _ = self.pointnet(input_xyz) #
        # global_feature=self.dgcnn.get_global_feature(input_xyz)
        global_feature = global_feature.squeeze(0)
        # print(f"global_feature:{global_feature.shape}")
        

        guided_feat = self.cross_attn(
            global_context=global_feature,
            local_feat=feat
        )
        # print(f"gudied_feat:{guided_feat.shape}")
        # print(f"feat:{feat.shape}")
        # # 4. 动态特征融合
        fused = self.dynamic_fusion(
            torch.cat([guided_feat, feat], dim=1)
        )

        score = self.score_net(fused).squeeze()# 对每个点进行平均，输出复杂度评分
        # print(score.shape)
        return score 
# models/base_model.py

def extract_basis_centers(enc_svh, encoder_only: bool = True, encoder_depth: int = 0):
    """
    从SparseFeatureHierarchy中提取 basis 特征对应的体素中心
    支持两种模式：
    - 只提 encoder的那一层 (默认 encoder_only=True)
    - 或者提全部 depth的体素 (encoder_only=False)

    Args:
        enc_svh: SparseFeatureHierarchy
        encoder_only (bool): 是否只提 encoder那一层
        encoder_depth (int): encoder所在的层，一般是0

    Returns:
        basis_centers: (N_voxel, 3) Tensor
    """
    if encoder_only:
        grid = enc_svh.grids[encoder_depth]
        if grid is None or grid.num_voxels == 0:
            return None
        basis_centers = grid.grid_to_world(grid.active_grid_coords().float())
        return basis_centers
    else:
        centers = []
        for d in range(enc_svh.depth):
            grid = enc_svh.grids[d]
            if grid is None or grid.num_voxels == 0:
                continue
            centers_d = grid.grid_to_world(grid.active_grid_coords().float())
            centers.append(centers_d)
        if len(centers) == 0:
            return None
        basis_centers = torch.cat(centers, dim=0)  # [N_voxel_total, 3]
        return basis_centers

def ball_query(xyz, radius=0.5, max_neighbors=8):
    """
    对每个点找半径范围内的邻居
    """
    
    dist = torch.cdist(xyz, xyz)  # (N, N)
    idx = dist.argsort(dim=-1)[:, 1:max_neighbors+1]  # 除去自己，取最近max_neighbors个

    dist_to_neighbors = dist.gather(1, idx)  # 每个点到其邻居的距离
    mask = dist_to_neighbors > radius

    if mask.any():
        idx[mask] = idx[:, 0:1].expand_as(mask)[mask]  # 只对超出半径的地方替换
    return idx

class SelectiveLocalAttentionRefiner(nn.Module):
    def __init__(self, feature_dim, topk_ratio=0.3, k_neighbors=8, radius=0.5):
        super().__init__()
        self.topk_ratio = topk_ratio
        self.k = k_neighbors
        self.radius = radius

        self.query_proj = nn.Linear(feature_dim, feature_dim)
        self.key_proj = nn.Linear(feature_dim, feature_dim)
        self.value_proj = nn.Linear(feature_dim, feature_dim)
        self.final_proj = nn.Linear(feature_dim, feature_dim)

    def forward(self, xyz, feats, region_score):
        """
        Args:
            xyz: (N, 3) - 体素中心
            feats: (N, C) - 特征
            region_score: (N, ) - 区域复杂度得分
        """
        N, C = feats.shape

        # 1. 选择 TopK复杂区域
        k_top = int(self.topk_ratio * N)
        _, topk_idx = torch.topk(region_score, k_top, largest=True)

        # 2. 只在复杂区域做attention
        center_xyz = xyz[topk_idx]   # (K, 3)
        center_feats = feats[topk_idx]  # (K, C)

        # 3. 建立邻域
        neighbors_idx = ball_query(xyz, self.radius, self.k)  # (N, k)
        neighbor_feats = feats[neighbors_idx[topk_idx]]  # (K, k, C)

        # 4. 投影
        q = self.query_proj(center_feats)  # (K, C)
        k = self.key_proj(neighbor_feats)  # (K, k, C)
        v = self.value_proj(neighbor_feats)  # (K, k, C)

        # 5. 注意力
        attn = (q.unsqueeze(1) * k).sum(-1) / (q.shape[-1] ** 0.5)  # (K, k)
        attn = F.softmax(attn, dim=-1)

        # 6. 加权邻域特征
        agg = (attn.unsqueeze(-1) * v).sum(1)  # (K, C)

        refined_feats = feats.clone()
        refined_feats[topk_idx] = feats[topk_idx] + self.final_proj(agg)  # 只更新复杂区域特征

        return refined_feats
