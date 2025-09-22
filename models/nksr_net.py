# Copyright (c) 2023, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
#
# NVIDIA CORPORATION & AFFILIATES and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION & AFFILIATES is strictly prohibited.

import gc
import random
from typing import Optional
import os
import torch
import numpy as np
from nksr import NKSRNetwork, SparseFeatureHierarchy
from nksr.fields import KernelField, NeuralField, LayerField
from nksr.configs import load_checkpoint_from_url
from models import * 
from pycg import exp, vis
from models.diffusion_model import DiffusionModel
from dataset.base import DatasetSpec as DS, list_collate
from models.base_model import BaseModel
from pycg.isometry import ScaledIsometry
import torch.optim as optim
import torch.nn as nn
from models.diffusion_arch import DiffusionNet
from models.base_model import RegionScoringModule
from models.base_model import FusionAttention
# from models.base_model import AttentionBlock
# from models.base_model import SelectiveLocalAttentionRefiner
# from models.base_model import extract_basis_centers
import matplotlib.pyplot as plt
import open3d as o3d
from pytorch_lightning.utilities.rank_zero import rank_zero_only
import csv


# Cache SVH during training, as backward also needs them.
#   (this is due to the intrusive_ptr in ctx only stores the pointer)

SVH_CACHE = []

class Model(BaseModel):
    def __init__(self, hparams):
        super().__init__(hparams)
        self.training_phase = "diffusion"  # ["diffusion", "joint"]
        self.main_feat_dim = 32            # 主网络特征维度
        self.diff_feat_dim = hparams.diffusion_model_specs_cond.point_feature_dim
        self.network = NKSRNetwork(self.hparams)
        self.region_score = RegionScoringModule(
            feat_dim=32, 
            hidden_dim=128,
            num_points=1000,
            K=3
        )
        self.fusion_attention=FusionAttention(input_dim=128, output_dim=32)
        self.feat_proj = nn.Linear(32, 128)

        if self.hparams.cond:
            self.diffusion_model = DiffusionModel(
                model=DiffusionNet(**self.hparams.diffusion_model_specs_cond,**self.hparams.diffusion_specs_cond),
                hparams=self.hparams
            )
        else:
            self.diffusion_model = DiffusionModel(
                model=DiffusionNet(**self.hparams.diffusion_model_specs_uncond,**self.hparams.diffusion_specs_uncond),
                hparams=self.hparams
            )

        if self.hparams.url:
            ckpt_data = load_checkpoint_from_url(self.hparams.url)
            self.network.load_state_dict(ckpt_data['state_dict'])
        self._freeze_components()

    def _freeze_components(self):
        """动态冻结组件"""
        if not hasattr(self, 'network'):
            raise RuntimeError("network 属性未初始化！请检查 __init__ 方法")  
    # 原有冻结逻辑...
        if hasattr(self, 'diffusion_model'):  # [!新增保护]
            diffusion_params = self.diffusion_model.parameters()
        else:
            diffusion_params = []
        # 主网络冻结规则
        for p in self.network.parameters():
            p.requires_grad = (self.training_phase == "joint")

        for p in self.diffusion_model.parameters():
            p.requires_grad = (self.training_phase == "diffusion")

    # 确保在切换阶段时调用参数冻结
    def switch_training_phase(self):
        assert self.training_phase in ["diffusion", "joint"]
        if self.training_phase == "diffusion":
            self.training_phase = "joint"
            self.diffusion_model.eval()
            print('Switching to joint training phase')
        else:
            self.training_phase = "diffusion"
            print('Switching to diffusion training phase')
        self._freeze_components()

    @exp.mem_profile(every=1)
    def forward(self, batch, out: dict):
        input_xyz = batch[DS.INPUT_PC][0].to(self.device)#GPU
        # print(input_xyz.shape)
        assert input_xyz.ndim == 2, "Can only forward single batch."
        if self.hparams.feature == 'normal':
            assert DS.TARGET_NORMAL in batch.keys(), "normal must be provided in this config!"
            feat = batch[DS.TARGET_NORMAL][0]
        elif self.hparams.feature == 'sensor':
            assert DS.INPUT_SENSOR_POS in batch.keys(), "sensor must be provided in this config!"
            view_dir = batch[DS.INPUT_SENSOR_POS][0] - input_xyz
            view_dir = view_dir / (torch.linalg.norm(view_dir, dim=-1, keepdim=True) + 1e-6)
            feat = view_dir
        else:
            feat = None
        out['feat'] = feat
       
        enc_svh = SparseFeatureHierarchy(
            voxel_size=self.hparams.voxel_size,
            depth=self.hparams.tree_depth,
            device=self.device
        )
        enc_svh.build_point_splatting(input_xyz)

        if self.hparams.runtime_density:
            q_xyz = torch.unique(torch.div(input_xyz, self.hparams.voxel_size).floor().int(), dim=0)
            density = input_xyz.size(0) / q_xyz.size(0)
            exp.logger.info(f"Density {density}, # pts = {input_xyz.size(0)}")

        if self.hparams.runtime_visualize:
            vis.show_3d([vis.pointcloud(input_xyz, normal=feat)], enc_svh.get_visualization())

        feat ,cond_normal= self.network.encoder(input_xyz, feat, enc_svh, 0)
        N, _ = input_xyz.shape
        if self.region_score is None:
            self.region_score = RegionScoringModule(
                feat_dim=32, hidden_dim=128, num_points=N
            ).to(input_xyz.device)
        region_score = self.region_score(input_xyz,feat)  # [n]
        #消融实验
        # region_score = torch.rand(feat.shape[0], device=feat.device)
        out['region_score'] = region_score 
        num_voxels = feat.shape[0]
        top_k = min(8000, num_voxels)
        _, top_k_indices = torch.topk(region_score, k=top_k, largest=True)
        feat_top = feat[top_k_indices]
        cond_normal_top = cond_normal[top_k_indices] if cond_normal is not None else None
        region_score_top = region_score[top_k_indices]
        # print(f"feat.shape={feat.shape}, top_k={top_k}, region_score.min={region_score.min()}, max={region_score.max()}")
        if self.training_phase == "diffusion":
            # 梯度双重阻断
            with torch.no_grad():  # 冻结主网络计算图
                diffusion_feat = self.feat_proj(feat.detach())  # 阻断梯度流 
                diffusion_top = diffusion_feat[top_k_indices]
            # 扩散模型前向
            loss, loss_100, loss_1000, model_out= self.diffusion_model.diffusion_model_from_latent(
                x_start=diffusion_top,  # 确保参数名正确
                cond=cond_normal_top,    # 条件数据
                # region_score=region_score_top #区域感知分数
                region_score=None#消融实验
            )
            torch.cuda.empty_cache()
            return {
            'diffusion_out': model_out,
            'loss': loss,
            'loss_100': loss_100,
            'loss_1000': loss_1000,
            
            }
        else:
            # 扩散模型生成增强特征
            diffusion_feat = self.feat_proj(feat)
            diffusion_top = diffusion_feat[top_k_indices]
            with torch.no_grad():
                _, _, _, enhanced_feat = self.diffusion_model. diffusion_model_from_latent(
                    x_start=diffusion_top,
                    cond=cond_normal_top,
                    # region_score=region_score_top
                    region_score=None
         
                )
            enhanced_feat = enhanced_feat.detach().requires_grad_(True) 
            fused_feat = self.fusion_attention(enhanced_feat, feat_top)
            enhanced_full = feat.clone()
            enhanced_full[top_k_indices] = fused_feat
            feat = enhanced_full    
            torch.cuda.empty_cache()

        feat, dec_svh, udf_svh = self.network.unet(
            feat, enc_svh,
            adaptive_depth=self.hparams.adaptive_depth,
            gt_decoder_svh=out.get('gt_svh', None)
        )
        out.update({'enc_svh': enc_svh, 'dec_svh': dec_svh, 'dec_tmp_svh': udf_svh})
       

       
        if all([dec_svh.grids[d] is None for d in range(self.hparams.adaptive_depth)]):
            if self.trainer.training or self.trainer.validating:
                # In case training data is corrupted (pd & gt not aligned)...
                exp.logger.warning("Empty grid detected during training/validation.")
                return None

        out.update({'enc_svh': enc_svh, 'dec_svh': dec_svh, 'dec_tmp_svh': udf_svh})
        if self.trainer.training:
            SVH_CACHE.append([enc_svh, dec_svh, udf_svh])

        if self.hparams.geometry == 'kernel':
            output_field = KernelField(
                svh=dec_svh,
                interpolator=self.network.interpolators,
                features=feat.basis_features,
                approx_kernel_grad=False
            )

            normal_xyz = torch.cat([dec_svh.get_voxel_centers(d) for d in range(self.hparams.adaptive_depth)])
            normal_value = torch.cat([feat.normal_features[d] for d in range(self.hparams.adaptive_depth)])
            if self.hparams.solver_verbose:
                output_field.solver_config['verbose'] = True
            

            normal_xyz = torch.cat([dec_svh.get_voxel_centers(d) for d in range(self.hparams.adaptive_depth)])
            normal_value = torch.cat([feat.normal_features[d] for d in range(self.hparams.adaptive_depth)])
            normal_weight = self.hparams.solver.normal_weight / normal_xyz.size(0) * \
                (self.hparams.voxel_size ** 2)
            # print(f"solve_non_fused() input points: {input_xyz.shape}, voxel centers: {normal_xyz.shape}")
            output_field.solve_non_fused(
                pos_xyz=input_xyz,
                normal_xyz=normal_xyz,
                normal_value=-normal_value,
                pos_weight=self.hparams.solver.pos_weight / input_xyz.size(0),
                normal_weight=normal_weight,
                reg_weight=1.0
            )
          
        elif self.hparams.geometry == 'neural':
            output_field = NeuralField(
                svh=dec_svh,
                decoder=self.network.sdf_decoder,
                features=feat.basis_features
            )

        else:
            raise NotImplementedError

        if self.hparams.udf.enabled:
            mask_field = NeuralField(
                svh=udf_svh,
                decoder=self.network.udf_decoder,
                features=feat.udf_features
            )
            mask_field.set_level_set(2 * self.hparams.voxel_size)
        else:
            mask_field = LayerField(dec_svh, self.hparams.adaptive_depth)
        output_field.set_mask_field(mask_field)

        out.update({
            'structure_features': feat.structure_features,
            'normal_features': feat.normal_features,
            'basis_features': feat.basis_features,
            'field': output_field
        })
        return out
    def on_after_backward(self):
        super().on_after_backward()
        SVH_CACHE.clear()

    def transform_field_visualize(self, field: torch.Tensor):
        spatial_config = self.hparams.supervision.spatial
        if spatial_config.gt_type == "binary":
            return torch.tanh(field)
        else:
            if spatial_config.pd_transform:
                from models.loss import KitchenSinkMetricLoss
                return KitchenSinkMetricLoss.transform_field(self.hparams, field)
            else:
                return field
  
    def compute_gt_svh(self, batch, out):
        if 'gt_svh' in out.keys():
            return out['gt_svh']

        if DS.GT_GEOMETRY in batch.keys():
            ref_geometry = batch[DS.GT_GEOMETRY][0]
            ref_xyz, ref_normal, _ = ref_geometry.torch_attr()
        else:
            ref_xyz, ref_normal = batch[DS.GT_DENSE_PC][0], batch[DS.GT_DENSE_NORMAL][0]

        gt_svh = SparseFeatureHierarchy(
            voxel_size=self.hparams.voxel_size,
            depth=self.hparams.tree_depth,
            device=self.device
        )

        if self.hparams.adaptive_policy.method == "normal":
            gt_svh.build_adaptive_normal_variation(
                ref_xyz, ref_normal,
                tau=self.hparams.adaptive_policy.tau,
                adaptive_depth=self.hparams.adaptive_depth
            )
        else:
            # Not recommended, removed
            raise NotImplementedError

        out['gt_svh'] = gt_svh
        return gt_svh

    @exp.mem_profile(every=1)
    def compute_loss(self, batch, out, compute_metric: bool):
        loss_dict = exp.TorchLossMeter()
        metric_dict = exp.TorchLossMeter()
        if self.training_phase == "diffusion":
        # 仅计算扩散损失
            loss = out['loss']
            loss_100 = out.get('loss_100', 0.0)
            loss_1000 = out.get('loss_1000', 0.0)
            
            # normal_loss=out.get('normal_loss',0.0)
        
            # 将损失值添加到 TorchLossMeter
            loss_dict.add_loss('diffusion_loss', loss)
            loss_dict.add_loss('loss_100', loss_100)
            loss_dict.add_loss('loss_1000', loss_1000)
            
        else:
            loss_dict = exp.TorchLossMeter()
            metric_dict = exp.TorchLossMeter()

            from models.loss import GTSurfaceLoss, SpatialLoss, StructureLoss, UDFLoss, ShapeNetIoUMetric,EikonalLoss

            SpatialLoss.apply(self.hparams, loss_dict, metric_dict, batch, out, compute_metric)
            GTSurfaceLoss.apply(self.hparams, loss_dict, metric_dict, batch, out, compute_metric)
            EikonalLoss.apply(self.hparams, loss_dict, metric_dict, batch, out, compute_metric)
            

            self.compute_gt_svh(batch, out)
            StructureLoss.apply(self.hparams, loss_dict, metric_dict, batch, out, compute_metric)
            # StructureSmoothnessLoss.apply(self.hparams, loss_dict, metric_dict, batch, out, compute_metric)

            UDFLoss.apply(self.hparams, loss_dict, metric_dict, batch, out, compute_metric)
            ShapeNetIoUMetric.apply(self.hparams, loss_dict, metric_dict, batch, out, compute_metric)

        return loss_dict, metric_dict

    @rank_zero_only
    def log_visualizations(self, batch, out, batch_idx):
        if self.trainer.logger is None:
            return
        if self.training_phase == "diffusion":
            return
        with torch.no_grad():
            field = out['field']
            if field is None:
                return

            if not self.hparams.no_mesh_vis:
                mesh_res = field.extract_dual_mesh()
                mesh = vis.mesh(mesh_res.v, mesh_res.f)
                self.log_geometry("pd_mesh", mesh)
        current_device = next(self.parameters()).device
      
    def should_use_pd_structure(self, is_val):
        # In case this returns True:
        #   - The tree generation would completely rely on prediction, so does the supervision signal.
        prob = (self.trainer.global_step - self.hparams.structure_schedule.start_step) / \
               (self.hparams.structure_schedule.end_step - self.hparams.structure_schedule.start_step)
        prob = min(max(prob, 0.0), 1.0)
        if not is_val:
            self.log("pd_struct_prob", prob, prog_bar=True, on_step=True, on_epoch=False)
        return random.random() < prob

    # @exp.mem_profile(every=1)
    def train_val_step(self, batch, batch_idx, is_val):
        if batch_idx % 100 == 0:
            gc.collect()

        out = {'idx': batch_idx}
        if not self.should_use_pd_structure(is_val):
            self.compute_gt_svh(batch, out)

        with exp.pt_profile_named("forward"):
            out = self(batch, out)

        # OOM Guard.
        if out is None:
            return None

        with exp.pt_profile_named("loss"):
            loss_dict, metric_dict = self.compute_loss(batch, out, compute_metric=is_val)

        if not is_val:
            self.log_dict_prefix('train_loss', loss_dict)
            if batch_idx % 200 == 0 and self.training_phase != "diffusion":
                self.log_visualizations(batch, out, batch_idx)
        else:
            self.log_dict_prefix('val_metric', metric_dict)
            self.log_dict_prefix('val_loss', loss_dict)
        if self.training_phase != "diffusion":
            loss_sum = loss_dict.get_sum()
        else:
            loss_sum = loss_dict['diffusion_loss']
        if is_val and torch.any(torch.isnan(loss_sum)):
            exp.logger.warning("Get nan val loss during validation. Setting to 0.")
            loss_sum = 0
        self.log('val_loss' if is_val else 'train_loss/sum', loss_sum)

        return loss_sum

    def test_step(self, batch, batch_idx):
        self.training_phase = "joint"
        # self.switch_training_phase()
        test_transform, test_inv_transform = None, None
        if self.hparams.test_transform is not None:
            test_transform = ScaledIsometry.from_matrix(np.array(self.hparams.test_transform))
            test_inv_transform = test_transform.inv()

        self.log('source', batch[DS.SHAPE_NAME][0])

        out = {'idx': batch_idx}
        self.transform_batch_input(batch, test_transform)

        if self.hparams.test_use_gt_structure:
            self.compute_gt_svh(batch, out)

        out = self(batch, out)
        if out is None:
            exp.logger.warning(f"[Batch {batch_idx}] Model forward returned None. Possibly due to empty SVH.")
            return None
        field = out['field']
        mesh_res = field.extract_dual_mesh(grid_upsample=self.hparams.test_n_upsample)
        mesh = vis.mesh(mesh_res.v, mesh_res.f)

        self.transform_batch_input(batch, test_inv_transform)
        if test_inv_transform is not None:
            mesh = test_inv_transform @ mesh

        if DS.GT_GEOMETRY in batch.keys():
            ref_geometry = batch[DS.GT_GEOMETRY][0]
            ref_xyz, ref_normal, _ = ref_geometry.torch_attr()
        else:
            ref_geometry = None
            ref_xyz, ref_normal = batch[DS.GT_DENSE_PC][0], batch[DS.GT_DENSE_NORMAL][0]

        if self.hparams.test_print_metrics:
            from metrics import MeshEvaluator

            evaluator = MeshEvaluator(
                n_points=int(5e6) if ref_geometry is not None else int(5e5),
                metric_names=MeshEvaluator.ESSENTIAL_METRICS)
            onet_samples = None
            if DS.GT_ONET_SAMPLE in batch:
                # print("✅ GT_ONET_SAMPLE found! Processing IoU...")
                onet_samples = [
                    batch[DS.GT_ONET_SAMPLE][0][0].cpu().numpy(),
                    batch[DS.GT_ONET_SAMPLE][1][0].cpu().numpy()
                ]
      
            eval_dict = evaluator.eval_mesh(mesh, ref_xyz, ref_normal, onet_samples=onet_samples)
            self.log_dict(eval_dict)
            exp.logger.info("Metric: " + ", ".join([f"{k} = {v:.4f}" for k, v in eval_dict.items()]))

        input_pc = batch[DS.INPUT_PC][0]

        if self.record_folder is not None:
            # Record also input for comparison.
            self.test_log_data({
                'input': vis.pointcloud(input_pc, normal=out['feat']),
                'mesh': mesh
            })

        if self.hparams.visualize:
            exp.logger.info(f"Visualizing data {batch[DS.SHAPE_NAME][0]}...")
            # scenes = vis.show_3d(
            #     [vis.pointcloud(input_pc), mesh],
            #     [vis.pointcloud(ref_xyz, normal=ref_normal)],
            #     point_size=1, use_new_api=False, show=not self.overfit_logger.working,
            #     viewport_shading='NORMAL', cam_path=f"../cameras/{self.get_dataset_short_name()}.bin"
            # )
            # self.overfit_logger.log_overfit_visuals({'scene': scenes[0]})

            exp.logger.info(f"Saving visualization data {batch[DS.SHAPE_NAME][0]}...")
            import open3d as o3d
            os.makedirs("reconstruction/ABC", exist_ok=True)

            # 保存点云
            pc_o3d = o3d.geometry.PointCloud()
            pc_o3d.points = o3d.utility.Vector3dVector(input_pc.cpu().numpy())
            shape_name = batch[DS.SHAPE_NAME][0].replace("/", "_")
            # if 'feat' in out:
                # pc_o3d.normals = o3d.utility.Vector3dVector(out['feat'].cpu().numpy())
            o3d.io.write_point_cloud(f"reconstruction/ABC/pointcloud_{shape_name}.ply", pc_o3d)
        

            # 保存参考点云
            # ref_pc_o3d = o3d.geometry.PointCloud()
            # ref_pc_o3d.points = o3d.utility.Vector3dVector(ref_xyz.cpu().numpy())
            # ref_pc_o3d.normals = o3d.utility.Vector3dVector(ref_normal.cpu().numpy())
            # # o3d.io.write_point_cloud(f"3k_re/ref_pointcloud_test_{batch_idx}.ply", ref_pc_o3d)
            # o3d.io.write_point_cloud(f"reconstruction/scannet/ref_{shape_name}.ply", ref_pc_o3d)

            # 保存 mesh
            mesh_o3d = o3d.geometry.TriangleMesh()
            mesh_o3d.vertices = o3d.utility.Vector3dVector(mesh_res.v.cpu().numpy())
            mesh_o3d.triangles = o3d.utility.Vector3iVector(mesh_res.f.cpu().numpy())
            o3d.io.write_triangle_mesh(f"reconstruction/ABC/mesh_{shape_name}.obj", mesh_o3d)
            # o3d.io.write_triangle_mesh(f"3k_re/mesh_test_{batch_idx}.obj", mesh_o3d)

    @classmethod
    def transform_batch_input(cls, batch, transform: Optional[ScaledIsometry]):
        if transform is None:
            return
        batch[DS.INPUT_PC][0] = transform @ batch[DS.INPUT_PC][0]
        if DS.TARGET_NORMAL in batch:
            batch[DS.TARGET_NORMAL][0] = transform.rotation @ batch[DS.TARGET_NORMAL][0]
        if DS.INPUT_SENSOR_POS in batch:
            batch[DS.INPUT_SENSOR_POS][0] = transform @ batch[DS.INPUT_SENSOR_POS][0]

    def get_dataset_spec(self):
        all_specs = [DS.SHAPE_NAME, DS.INPUT_PC,
                     DS.GT_DENSE_PC, DS.GT_DENSE_NORMAL, DS.GT_ONET_SAMPLE,
                     DS.GT_GEOMETRY]
        if self.hparams.feature == 'normal':
            all_specs.append(DS.TARGET_NORMAL)
        elif self.hparams.feature == 'sensor':
            all_specs.append(DS.INPUT_SENSOR_POS)
        return all_specs

    def get_collate_fn(self):
        return list_collate

    def get_hparams_metrics(self):
        return [('val_loss', True)]
    
