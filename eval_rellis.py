# Copyright 2022 - Valeo Comfort and Driving Assistance - Gilles Puy @ valeo.ai
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import os
import yaml
import torch
import argparse
import spmixnet
import numpy as np
from tqdm import tqdm
from spmixnet import Segmenter
from datasets import Rellis3D, Collate


if __name__ == "__main__":
    # --- Arguments
    parser = argparse.ArgumentParser(description="Evaluation")
    parser.add_argument("--config", type=str, help="Path to config file")
    parser.add_argument("--ckpt", type=str, help="Path to checkpoint")
    parser.add_argument(
        "--path_dataset", type=str, help="Path to Rellis-3D dataset"
    )
    parser.add_argument("--result_folder", type=str, help="Path to where result folder")
    parser.add_argument(
        "--num_votes", type=int, default=1, help="Number of test time augmentations"
    )
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--phase", required=True, help="val or test")
    args = parser.parse_args()
    assert args.num_votes % args.batch_size == 0
    os.makedirs(args.result_folder, exist_ok=True)

    # --- Load config file
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # --- Rellis-3D remap
    with open("./datasets/rellis.yaml") as stream:
        rellisyaml = yaml.safe_load(stream)
    remapdict = rellisyaml["learning_map_inv"]
    maxkey = max(remapdict.keys())
    remap_lut = np.zeros((maxkey + 100), dtype=np.int32)
    remap_lut[list(remapdict.keys())] = list(remapdict.values())

    # --- Dataloader
    tta = args.num_votes > 1
    dataset = Rellis3D(
        rootdir=args.path_dataset,
        input_feat=config["embedding"]["input_feat"],
        voxel_size=config["embedding"]["voxel_size"],
        num_neighbors=config["embedding"]["neighbors"],
        dim_proj=config["spmixnet"]["dim_proj"],
        grids_shape=config["spmixnet"]["grids_size"],
        fov_xyz=config["spmixnet"]["fov_xyz"],
        phase=args.phase,
        tta=tta,
    )
    if args.num_votes > 1:
        new_list = []
        for f in dataset.im_idx:
            for v in range(args.num_votes):
                new_list.append(f)
        dataset.im_idx = new_list
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=Collate(),
    )
    args.num_votes = args.num_votes // args.batch_size

    # --- Build network
    net = Segmenter(
        input_channels=config["embedding"]["size_input"],
        feat_channels=config["spmixnet"]["nb_channels"],
        depth=config["spmixnet"]["depth"],
        grid_shape=config["spmixnet"]["grids_size"],
        nb_class=config["classif"]["nb_class"],
        drop_path_prob=config["spmixnet"]["drop"],
    )
    net = net.cuda()

    # --- Load weights
    ckpt = torch.load(args.ckpt, map_location="cuda:0", weights_only=False)
    try:
        net.load_state_dict(ckpt["net"])
    except:
        # If model was trained using DataParallel or DistributedDataParallel
        state_dict = {}
        for key in ckpt["net"].keys():
            state_dict[key[len("module."):]] = ckpt["net"][key]
        net.load_state_dict(state_dict)
    net.compress()
    net.eval()

    # --- Re-activate droppath if voting
    if tta:
        for m in net.modules():
            if isinstance(m, spmixnet.backbone.DropPath):
                m.train()

    # --- Evaluation
    id_vote = 0
    for it, batch in enumerate(
        tqdm(loader, bar_format="{desc:<5.5}{percentage:3.0f}%|{bar:50}{r_bar}")
    ):
        # Reset vote
        if id_vote == 0:
            vote = None

        # Network inputs
        feat = batch["feat"].cuda(non_blocking=True)
        coor = batch["coor"].cuda(non_blocking=True)
        sp_mats = batch["sp_mats"]
        density_maps = batch["density_maps"]
        for i in range(len(sp_mats)):
            sp_mats[i] = {key: val.cuda(non_blocking=True) for key, val in sp_mats[i].items()}
            density_maps[i] = density_maps[i].cuda(non_blocking=True)

        # Forward pass
        with torch.no_grad():
            out = net(feat, coor, sp_mats, density_maps)

        # Accumulate vote
        if vote is None:
            vote = out.softmax(dim=1)
        else:
            vote += out.softmax(dim=1)
        id_vote += 1

        # When all votes are accumulated
        if id_vote == args.num_votes:
            # Get argmax
            pred = vote.argmax(dim=1)

            # Save predictions
            for i in range(len(batch["file_paths"])):
                # Get original file name
                file_path = batch["file_paths"][i]
                pred_np = pred[i].cpu().numpy().astype(np.int32)
                # Remap to original labels
                pred_np = remap_lut[pred_np]
                # Save as bin file
                file_name = os.path.basename(file_path).replace(".bin", "_pred.bin")
                save_path = os.path.join(args.result_folder, file_name)
                pred_np.tofile(save_path)

            # Reset vote
            id_vote = 0