import math
import copy
import torch
from torch import nn, einsum
import torch.nn.functional as F
from inspect import isfunction
from collections import namedtuple
from functools import partial

from einops import rearrange, reduce
from einops.layers.torch import Rearrange

#from model.diffusion.model import * 
from diff_utils.helpers import * 

import numpy as np
import os
from statistics import mean
from tqdm.auto import tqdm
import open3d as o3d
from nksr.configs import load_checkpoint_from_url

from dataset.base import DatasetSpec as DS, list_collate
from models.base_model import BaseModel
from torch_cluster import knn_graph

# constants
ModelPrediction =  namedtuple('ModelPrediction', ['pred_noise', 'pred_x_start'])


class DiffusionModel(BaseModel):
    def __init__(
        self,
        model,
        hparams,
        timesteps = 1000, sampling_timesteps = None, beta_schedule = 'cosine',
        sample_pc_size = 682, perturb_pc = None,  crop_percent=0.25,
        loss_type = 'l2', objective = 'pred_x0', 
        data_scale = 1.0, data_shift = 0.0,
        p2_loss_weight_gamma = 0., # p2 loss weight, from https://arxiv.org/abs/2204.00227 - 0 is equivalent to weight of 1 across time - 1. is recommended
        p2_loss_weight_k = 1,
        target_dim=128,
        ddim_sampling_eta = 1.
    ):
        super().__init__(hparams)

        self.model = model
        self.projector = nn.Linear(384, target_dim) 
        # self.feature_projector = nn.Linear(target_dim, 3)
        self.objective = objective

        betas = linear_beta_schedule(timesteps) if beta_schedule == 'linear' else cosine_beta_schedule(timesteps)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value = 1.)

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)

        self.pc_size = sample_pc_size
        self.perturb_pc = perturb_pc 
        self.crop_percent = crop_percent
        assert self.perturb_pc in [None, "partial", "noisy"]

        self.loss_fn = F.l1_loss if loss_type=='l1' else F.mse_loss

        # sampling related parameters
        self.sampling_timesteps = default(sampling_timesteps, timesteps) # default num sampling timesteps to number of timesteps at training
        assert self.sampling_timesteps <= timesteps
        self.ddim_sampling_eta = ddim_sampling_eta
        
        # self.register_buffer('data_scale', torch.tensor(data_scale))
        # self.register_buffer('data_shift', torch.tensor(data_shift))

        # helper function to register buffer from float64 to float32
        register_buffer = lambda name, val: self.register_buffer(name, val.to(torch.float32))
                # 维护数据损失和法线损失的滑动均值
        self.data_loss_mean = torch.tensor(1.0)  # 初始化
        self.normal_loss_mean = torch.tensor(1.0)
        self.region_loss_mean = torch.tensor(1.0)
        self.register_buffer('delta_momentum', torch.tensor(0.0))
        

        register_buffer('betas', betas)
        register_buffer('alphas_cumprod', alphas_cumprod)
        register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        # above: equal to 1. / (1. / (1. - alpha_cumprod_tm1) + alpha_t / beta_t)
        register_buffer('posterior_variance', posterior_variance)
        # below: log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        register_buffer('posterior_log_variance_clipped', torch.log(posterior_variance.clamp(min =1e-20)))
        register_buffer('posterior_mean_coef1', betas * torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        register_buffer('posterior_mean_coef2', (1. - alphas_cumprod_prev) * torch.sqrt(alphas) / (1. - alphas_cumprod))
        
        # calculate p2 reweighting
        register_buffer('p2_loss_weight', (p2_loss_weight_k + alphas_cumprod / (1 - alphas_cumprod)) ** -p2_loss_weight_gamma)

        self.freeze_diffusion = False

  
    def _apply_param_freezing(self):
        """扩散模型参数冻结"""
        for p in self.parameters():
            p.requires_grad = not self.freeze_diffusion

    def predict_start_from_noise(self, x_t, t, noise):
        return (
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
            extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def predict_noise_from_start(self, x_t, t, x0):
        return (
            (x0 - extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t) / \
            extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        )

    @torch.no_grad()
    def ddim_sample(self, dim, batch_size, noise=None, clip_denoised = True, traj=False, cond=None):
        batch, device, total_timesteps, sampling_timesteps, eta, objective = batch_size, self.betas.device, self.num_timesteps, self.sampling_timesteps, self.ddim_sampling_eta, self.objective
        times = torch.linspace(0., total_timesteps, steps = sampling_timesteps + 2)[:-1]
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))

        traj = []

        x_T = default(noise, torch.randn(batch, dim, device = device)) 

        for time, time_next in tqdm(time_pairs, desc = 'sampling loop time step'):
            alpha = self.alphas_cumprod_prev[time]
            alpha_next = self.alphas_cumprod_prev[time_next]

            time_cond = torch.full((batch,), time, device = device, dtype = torch.long)

            model_input = (x_T, cond) if cond is not None else x_T
            pred_noise, x_start, *_ = self.model_predictions(model_input, time_cond)

            if clip_denoised:
                x_start.clamp_(-1., 1.)

            sigma = eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c = ((1 - alpha_next) - sigma ** 2).sqrt()

           
            noise = torch.randn_like(x_T) if time_next > 0 else 0.

            x_T = x_start * alpha_next.sqrt() + \
                  c * pred_noise + \
                  sigma * noise
            
            traj.append(x_T.clone())
    
        if traj:
            return x_T, traj
        else:
            return x_T

    @torch.no_grad()
    def sample(self, dim, batch_size, noise=None, clip_denoised = True, traj=False, cond=None):

        batch, device, objective = batch_size, self.betas.device, self.objective

        traj = []

        x_T = default(noise, torch.randn(batch, dim, device = device))

        for t in reversed(range(0, self.num_timesteps)):
            
            time_cond = torch.full((batch,), t, device = device, dtype = torch.long)

            model_input = (x_T, cond) if cond is not None else x_T
            pred_noise, x_start, *_ = self.model_predictions(model_input, time_cond)
            if clip_denoised:
                x_start.clamp_(-1., 1.)

            model_mean, _, model_log_variance = self.q_posterior(x_start = x_start, x_t = x_T, t = time_cond)

            noise = torch.randn_like(x_T) if t > 0 else 0. # no noise if t == 0

            x_T = model_mean + (0.5 * model_log_variance).exp() * noise
            
            traj.append(x_T.clone())
    
        if traj:
            return x_T, traj
        else:
            return x_T

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
            extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        # print(f"posterior_mean shape: {posterior_mean.shape}")
        return posterior_mean, posterior_variance, posterior_log_variance_clipped


    # "nice property": return x_t given x_0, noise, and timestep
    def q_sample(self, x_start, t, noise=None):
        
        noise = default(noise, lambda: torch.randn_like(x_start))
        #noise = torch.clamp(noise, min=-6.0, max=6.0)
        # print("noise shape: ", noise.shape)
        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )


    def forward(self, data, t, ret_pred_x=False, noise = None,cond=None):
        '''
        x_start: [B, D]
        t: [B]
        '''
        
        if isinstance(data, tuple):
            x_start, cond = data
            # 条件融合逻辑（示例：拼接）
        else:
            # 无条件时的处理
            x_start = data

        noise = default(noise, lambda: torch.randn_like(x_start)) 

        x = self.q_sample(x_start=x_start, t=t, noise=noise) 

        model_in = (x, cond) if cond is not None else x
        
        model_out = self.model(model_in, t)
        model_out = self.projector(model_out) 
        # model_out.requires_grad_(True)
       



        if self.objective == 'pred_noise':
            target = noise
        elif self.objective == 'pred_x0':
            target = x_start
        else:
            raise ValueError(f'unknown objective {self.objective}')
       
        data_loss = self.loss_fn(model_out, target, reduction = 'none')
        data_loss = reduce(data_loss, 'b ... -> b (...)', 'mean', b = x_start.shape[0]) # only one dim of latent so don't need this line 
        
        data_loss = data_loss * extract(self.p2_loss_weight, t, data_loss.shape)
        # self.data_loss_mean = 0.9 * self.data_loss_mean + 0.1 * data_loss.detach().mean()
        loss = data_loss

       
        unreduced_loss = loss.detach().clone().mean(dim=1)
        # loss, unreduced_loss = self.compute_loss(model_out, target, t, generated_pc, normals, lambda_normal=0.1)

        
        if ret_pred_x:
            return loss.mean(), x, target, model_out, unreduced_loss
        else:
            return loss.mean(), unreduced_loss

    def model_predictions(self, model_input, t):
        
        
        model_output = self.model(model_input, t, pass_cond=1)
        # print(f"model_output shape: {model_output.shape}")

        x = model_input[0] if type(model_input) is tuple else model_input

        if self.objective == 'pred_noise':
            pred_noise = model_output
            x_start = self.predict_start_from_noise(x, t, model_output)

        elif self.objective == 'pred_x0':
            pred_noise = self.predict_noise_from_start(x, t, model_output)
            x_start = model_output

        return ModelPrediction(pred_noise, x_start)


    
    # a wrapper function that only takes x_start (clean modulation vector) and condition
    # does everything including sampling timestep and returns loss, loss_100, loss_1000, prediction
    def diffusion_model_from_latent(self, x_start, cond=None ,region_score=None):
         #if self.perturb_pc is None and cond is not None:
        #    print("check whether to pass condition!!!")
    
        # STEP 1: sample timestep 
        # t_origin = torch.randint(0, self.num_timesteps, (x_start.shape[0],), device=x_start.device).long()
        # t=t_origin.float()
      
        if region_score is not None:
            # print(f"region_score={region_score}")
             # STEP 1: sample timestep 
            t_origin = torch.randint(0, self.num_timesteps, (x_start.shape[0],), device=x_start.device).long()
            t=t_origin.float()
            # 非线性动态缩放策略
            # 1. 评分预处理
            normalized_score = (region_score - region_score.min()) / (region_score.max() - region_score.min() + 1e-8)
        
            # 2. 动态调整系数计算
            score_std = torch.std(region_score).item()
            intensity = np.tanh(score_std * 5) * 0.3  # 降低标准差影响系数
        
            # 3. 时间步安全调整机制
            safe_scale = 1 - (t_origin.float() / self.num_timesteps)  # 防止上边界饱和
            delta = intensity * (normalized_score * 2 - 1) * safe_scale * 0.2 * self.num_timesteps
        
            # 4. 应用带动量约束的调整
            t = t_origin + delta
            t = torch.clamp(t, 0, self.num_timesteps-1)

            # print(f"[定向调节] 评分范围：{region_score.min():.3f}-{region_score.max():.3f}")
            # print(f"强度系数：{intensity:.3f} 时间步调整范围：±{0.2*self.num_timesteps:.1f}")
            # print(f"样本示例：")
            # print("原始评分 -> 原始t -> 调整t-差距")
            # for i in range(3):
            #     print(f"{region_score[i].item():.3f} -> {t_origin[i].item()} -> {t[i].item():.1f}->{t_origin[i].item()-t[i].item():.1f}}")
        else:
            t = torch.full((x_start.shape[0],), 750, device=x_start.device).long()
            # print("[消融] 使用固定时间步 t=250，关闭区域扰动调度")
            # print("[区域调度] 未使用 region_score,250 保持原始采样")

        t = t.long()
        if cond is not None:
            model_input = (x_start, cond)
        else:
            model_input = x_start

        # STEP 2: perturb condition
        # pc = perturb_point_cloud(cond, self.perturb_pc, self.pc_size, self.crop_percent) if cond is not None else None

        # STEP 3: pass to forward function
        loss, x, target, model_out, unreduced_loss = self(model_input, t,  ret_pred_x=True)
        loss_100 = unreduced_loss[t<300].mean().detach()
        loss_1000 = unreduced_loss[t>300].mean().detach()
        
        del x, target
        torch.cuda.empty_cache()
        return loss, loss_100, loss_1000, model_out

        
    def generate_from_pc(self, pc, load_pc=False, batch=5, save_pc=False, return_pc=False, ddim=False, perturb_pc=True):
        self.eval()

        with torch.no_grad():
            if load_pc:
                pc = sample_pc(pc, self.pc_size).to(pc.device).unsqueeze(0)

            if pc is None:
                input_pc = None
                save_pc = False
                full_perturbed_pc = None

            else:
                if perturb_pc:
                    full_perturbed_pc = perturb_point_cloud(pc, self.perturb_pc)
                    perturbed_pc = full_perturbed_pc[:, torch.randperm(full_perturbed_pc.shape[1])[:self.pc_size] ]
                    input_pc = perturbed_pc.repeat(batch, 1, 1)
                else:
                    full_perturbed_pc = pc
                    perturbed_pc = pc
                    input_pc = pc.repeat(batch, 1, 1)

           
            if save_pc: # save perturbed pc ply file for visualization
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(perturbed_pc.cpu().numpy().squeeze())
                o3d.io.write_point_cloud("{}/input_pc.ply".format(save_pc), pcd)
            
            sample_fn = self.ddim_sample if ddim else self.sample
            samp,_ = sample_fn(dim=self.model.dim_in_out, batch_size=batch, traj=False, cond=input_pc)
          

        if return_pc:
            return samp, perturbed_pc
        return samp

    def generate_unconditional(self, num_samples):
        self.eval()
        with torch.no_grad():
            samp,_ = self.sample(dim=self.model.dim_in_out, batch_size=num_samples, traj=False, cond=None)

        return samp