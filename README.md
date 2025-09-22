# Adaptive Diffusion Refinement for Enhanced 3D Surface Reconstruction under Geometric Complexity

**Adaptive Diffusion Refinement for Enhanced 3D Surface Reconstruction under Geometric Complexity**<br>

Abstract: *Three-dimensional point cloud reconstruction aims to recover continuous, geometrically consistent surfaces from sparse, unstructured samples, playing a pivotal role in 3D perception and modeling systems. Traditional methods often struggle with spatial nonuniformity and abrupt geometric changes, leading to over-smoothing or artifacts. To address these challenges, we introduce a Geometry-Complexity-Aware Diffusion (GCAD) framework that employs diffusion as a region-adaptive feature refiner. This framework utilizes regional complexity scores to drive adaptive timestep allocation and integrates multi-scale features via a confidence-aware fusion module, improving stability and consistency under sparse and noisy inputs. Experiments on ShapeNet, SyntheticRoom, and ScanNet demonstrate consistent improvements over strong baselines, with GCAD achieving a 15% reduction in Chamfer Distance and a 10% increase in F-score on ShapeNet. The adaptive scheduling mechanism also ensures a better balance between quality and computational efficiency. Our findings substantiate the effectiveness of geometry-complexity-aware adaptive refinement in enhancing reconstruction accuracy and geometric consistency.*


## Environment setup

We recommend using the Python and PyTorch to run our algorithm. To install all dependencies using [conda](https://www.anaconda.com/):

```bash
# Clone the repository
git clone https://github.com/kamiya1001hana/GCAD.git
cd GACD

# Create conda environment
conda env create
conda activate gacd
pip install -r requirements.txt
# Install NKSR
pip install nksr -f https://nksr.huangjh.tech/whl/torch-2.0.0+cu118.html
```


## Reproducing results from the paper

Our training and inference system is based on the [Zeus Deep Learning](ZEUS_DL.md) infrastructure, supporting both tensorboard and wandb (recommended) as loggers. To config Zeus, copy the default yaml file and modify the related paths:

```bash
cp configs/default/zeus.yaml zeus_config.yaml
```

Modify the contents of `zeus_config.yaml` as needed to include your `wandb` account name and checkpoint/test results save directory.

### Dataset

Data download links:
### ShapeNet Scene Dataset
ShapeNet(73.4 GB): Data is available [here](https://s3.eu-central-1.amazonaws.com/avg-projects/occupancy_networks/data/dataset_small_v1.1.zip) (taken from [Occupancy Networks](https://github.com/autonomousvision/occupancy_networks)). Put the extracted `onet` folder under `../data/shapenet`.

### Synthetic Indoor Scene Dataset

You can download the preprocessed data (144 GB) using

```
bash scripts/download_data.sh
```

This script should download and unpack the data automatically into the `../data/synthetic_room_dataset` folder.  


### ScanNet
Download ScanNet v2 data from the [official ScanNet website](https://github.com/ScanNet/ScanNet).
Then, you can preprocess data with:
`scripts/dataset_scannet/build_dataset.py` and put into `../data/ScanNet` folder.  


### Train
The main training script is `train.py`. We provide different config files for the different datasets we've benchmarked in our paper:
```bash
# ShapeNet small noise 1K input
python train.py configs/shapenet/train_1k_perfect.yaml  
# ShapeNet medium noise 3K input
python train.py configs/shapenet/train_3k_noise.yaml
# ShapeNet big noise 3K input
python train.py configs/shapenet/train_3k_noiser.yaml
# Synthetic room dataset noisy input
python train.py configs/syntheticroom/data_train.yaml
```

In addition, you can manually specify different training settings to obtain models that suit your needs. Common flags include:
- `--diffusion_epoch`:The number of diffusion training cycles is set to 20 by default.
- `--joint_epoch`:The number of joint training cycles is set to 70 by default.
- `--wname`: Additional experiment name to specify for wandb logger.
- `--voxel_size`: Size of the finest level of voxels.
- `--feature`: Additional feature to the encoder, `none` for nothing, `normal` (default) for normal input, `sensor` for sensor direction input.
- `--tree_depth`: Depth of the sparse feature hierarchy. Default is 4.

### Inference

You can either infer using your own trained models or our pre-trained checkpoints.

```bash
# From your own trained models
python test.py <PATH_TO_CONFIG> --ckpt <PATH_TO_CKPT>
```
Useful flags for `test.py` include:
- `-v` or `--visualize`: visualize the results during the test process.
- `--test_print_metrics`: print the metrics during testing.
- `--test_n_upsample`: level of geometric upsample. Recommended value is 4.


## Citation

```bibtex
@inproceedings{huang2023nksr,
  title={Neural Kernel Surface Reconstruction},
  author={Huang, Jiahui and Gojcic, Zan and Atzmon, Matan and Litany, Or and Fidler, Sanja and Williams, Francis},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={4369--4379},
  year={2023}
}
```


