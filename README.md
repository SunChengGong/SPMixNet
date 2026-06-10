# SPMixNet
![](./SPMixNet.png)
![](./HGCM.png)
![](./GASM.png)



## Installation

We use the following environment:
```
conda create -n spmixnet
conda activate spmixnet
conda install pytorch==1.11.0 torchvision==0.12.0 torchaudio==0.11.0 cudatoolkit=11.3 -c pytorch
pip install pyaml==23.12.0 tqdm==4.63.0 scipy==1.8.0 tensorboard==2.16.2
git clone https://github.com/valeoai/SPMixNet
cd SPMixNet
pip install -e ./
```

Alternatively, the code was updated on June 6, 2024 to make it compatible with `pytorch>=2.0`. You should able to use the following environment. In case of problem with this environment, please inform us by reporting an issue.
```
conda create -n spmixnet
conda activate spmixnet
conda install pytorch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 pytorch-cuda=12.1 -c pytorch -c nvidia
pip install pyaml==23.12.0 tqdm==4.63.0 scipy==1.13.1 tensorboard==2.16.2
git clone https://github.com/valeoai/SPMixNet
cd SPMixNet
pip install -e ./
```
## Dataset Preparation

This project uses two publicly available autonomous driving / off-road point cloud datasets: **SemanticKITTI** and **RELLIS-3D**.

### SemanticKITTI
- **How to obtain**: Please visit the official website to download the dataset.
- **Official website**: [https://semantic-kitti.org/dataset.html#download](https://semantic-kitti.org/dataset.html#download)

### RELLIS-3D
- **How to obtain**: Please visit the official GitHub repository and follow the instructions to download the dataset.
- **Official repository**: [https://github.com/unmannedlab/RELLIS-3D](https://github.com/unmannedlab/RELLIS-3D)

## Training


To train type
```
python launch_train.py \
--dataset semantic_kitti \
--path_dataset /path/to/kitti/ \
--log_path ./logs/SPMixNet-48-256__kitti \
--config ./configs/SPMixNet-48-256__kitti.yaml \
--multiprocessing-distributed \
--fp16
```
```
python launch_train.py 
--dataset rellis 
--path_dataset path 
--log_path ./logs/SPMixNet-48-256__rellis3d/ 
--config ./configs/SPMixNet-48-256__rellis3d.yaml 
--gpu 0 
--fp16
```

## Testing  models

To evaluate model, type
```
python launch_train.py \
--dataset semantic_kitti \
--path_dataset /path/to/kitti/ \
--log_path ./pretrained_models/SPMixNet-48-256__kitti/ \
--config ./configs/SPMixNet-48-256__kitti.yaml \
--fp16 \
--multiprocessing-distributed \
--restart \
--compress \
--eval
```

## visual
If you want to visualize, the steps I take are:
make predictions on the test set to obtain label files, 
then locally deploy the official SemanticKitti API, 
and perform visualization using your own dataset configuration along with the predicted label files.

Visualization in this project is based on [SemanticKITTI API](https://github.com/PRBonn/semantic-kitti-api). Depending on your environment setup, you can visualize both SemanticKITTI and RELLIS-3D datasets. Note that the visualization requires the configuration files provided in this repository, including color settings.

### Example Commands

1. **Activate the environment and download the code**  
```bash
conda activate semanticKitti
```
2.Visualize the dataset
```bash
python ./visualize.py --sequence 08 --dataset D:\*****
```
3.Visualize predictions from a model
```bash
python ./visualize.py --sequence 08 --dataset D:\*** --predictions D:\****
```






