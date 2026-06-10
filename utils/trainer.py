# Copyright 2022 - Valeo Comfort and Driving Assistance - Gilles Puy @ valeo.ai
# Licensed under the Apache License, Version 2.0 (the "License");
# ...

import torch
import warnings
import numpy as np
from tqdm import tqdm
from torch.cuda.amp import GradScaler
from torch.utils.tensorboard import SummaryWriter
from utils.metrics import overall_accuracy, fast_hist, per_class_iu, per_class_accuracy


class TrainingManager:
    def __init__(
        self,
        net,
        loss,
        loader_train,
        loader_val,
        train_sampler,
        optim,
        scheduler,
        max_epoch,
        path,
        rank,
        world_size,
        fp16=True,
        class_names=None,
        tensorboard=True,
        gradient_accumulation_steps=1,
    ):
        # Optim.
        self.optim = optim
        self.fp16 = fp16
        self.scaler = GradScaler() if fp16 else None
        self.scheduler = scheduler
        self.gradient_accumulation_steps = gradient_accumulation_steps

        # Dataloaders
        self.max_epoch = max_epoch
        self.loader_train = loader_train
        self.loader_val = loader_val
        self.train_sampler = train_sampler
        self.class_names = class_names

        # Network
        self.net = net
        self.rank = rank
        self.world_size = world_size
        print(f"Trainer on gpu: {self.rank}. World size:{self.world_size}.")

        # Loss
        self.loss = loss

        # Checkpoints
        self.best_miou = 0
        self.current_epoch = 0
        self.path_to_ckpt = path

        # Tensorboard
        if tensorboard and (self.rank == 0 or self.rank is None):
            self.writer_train = SummaryWriter(
                path + "/tensorboard/train/",
                purge_step=self.current_epoch * len(self.loader_train),
                flush_secs=30,
            )
            self.writer_val = SummaryWriter(
                path + "/tensorboard/val/",
                purge_step=self.current_epoch,
                flush_secs=30,
            )
        else:
            self.writer_val = None
            self.writer_train = None

    def print_log(self, running_loss, oAcc, mAcc, mIoU, ious):
        if self.rank == 0 or self.rank is None:
            log = (
                f"\nEpoch: {self.current_epoch:d} :\n"
                + f" Loss = {running_loss:.3f}"
                + f" - oAcc = {oAcc:.1f}"
                + f" - mAcc = {mAcc:.1f}"
                + f" - mIoU = {mIoU:.1f}"
            )
            print(log)
            # Per class score
            log = ""
            for i, s in enumerate(ious):
                if self.class_names is None:
                    log += f"Class {i}: {100 * s:.1f} - "
                else:
                    log += f"{self.class_names[i]}: {100 * s:.1f} - "
            print(log[:-3])
            print(f"Best mIoU was {self.best_miou:.1f}.")

    def gather_scores(self, list_tensors):
        if self.rank == 0:
            tensor_reduced = [
                [torch.empty_like(t) for _ in range(self.world_size)]
                for t in list_tensors
            ]
            for t, t_reduced in zip(list_tensors, tensor_reduced):
                torch.distributed.gather(t, t_reduced)
            tensor_reduced = [sum(t).cpu() for t in tensor_reduced]
            return tensor_reduced
        else:
            for t in list_tensors:
                torch.distributed.gather(t)

    def one_epoch(self, training=True):
        if training:
            net = self.net.train()
            loader = self.loader_train
            if self.rank == 0 or self.rank is None:
                print("\nTraining: %d/%d epochs" % (self.current_epoch, self.max_epoch))
            writer = self.writer_train
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(self.current_epoch)
        else:
            net = self.net.eval()
            loader = self.loader_val
            if self.rank == 0 or self.rank is None:
                print("\nValidation: %d/%d epochs" % (self.current_epoch, self.max_epoch))
            writer = self.writer_val

        print_freq = np.max((len(loader) // 10, 1))

        # Stat.
        running_loss = 0.0
        confusion_matrix = 0

        if self.rank == 0 or self.rank is None:
            bar_format = "{desc:<5.5}{percentage:3.0f}%|{bar:50}{r_bar}"
            loader = tqdm(loader, bar_format=bar_format)

        # reset gradient
        if training:
            self.optim.zero_grad(set_to_none=True)

        for it, batch in enumerate(loader):
            feat = batch["feat"].cuda(self.rank, non_blocking=True)
            labels = batch["labels_orig"].cuda(self.rank, non_blocking=True)
            batch["upsample"] = [up.cuda(self.rank, non_blocking=True) for up in batch["upsample"]]
            cell_ind = batch["cell_ind"].cuda(self.rank, non_blocking=True)
            occupied_cell = batch["occupied_cells"].cuda(self.rank, non_blocking=True)
            neighbors_emb = batch["neighbors_emb"].cuda(self.rank, non_blocking=True)
            net_inputs = (feat, cell_ind, occupied_cell, neighbors_emb)

            with torch.autocast("cuda", enabled=self.fp16):
                if training:
                    out = net(*net_inputs)
                else:
                    with torch.no_grad():
                        out = net(*net_inputs)

                # Upsample
                out_upsample = []
                for id_b, closest_point in enumerate(batch["upsample"]):
                    temp = out[id_b, :, closest_point]
                    out_upsample.append(temp.T)
                out = torch.cat(out_upsample, dim=0)

                loss = self.loss(out, labels)

            loss_for_log = loss.detach()
            running_loss += loss_for_log

            # Confusion matrix
            with torch.no_grad():
                nb_class = out.shape[1]
                pred_label = out.max(1)[1]
                where = labels != 255
                confusion_matrix += fast_hist(pred_label[where], labels[where], nb_class)

            # logs
            if it % print_freq == print_freq - 1 or it == len(loader) - 1:
                if self.train_sampler is not None:
                    out_stats = self.gather_scores([running_loss, confusion_matrix])
                else:
                    out_stats = [running_loss.cpu(), confusion_matrix.cpu()]

                if self.rank == 0 or self.rank is None:
                    oAcc = 100 * overall_accuracy(out_stats[1])
                    mAcc = 100 * np.nanmean(per_class_accuracy(out_stats[1]))
                    ious = per_class_iu(out_stats[1])
                    mIoU = 100 * np.nanmean(ious)
                    running_loss_reduced = out_stats[0].item() / self.world_size / (it + 1)

                    self.print_log(running_loss_reduced, oAcc, mAcc, mIoU, ious)

                    if writer is not None and (training or it == len(loader) - 1):
                        header = "Train" if training else "Test"
                        step = (
                            self.current_epoch * len(loader) + it
                            if training
                            else self.current_epoch
                        )
                        writer.add_scalar(header + "/loss", running_loss_reduced, step)
                        writer.add_scalar(header + "/oAcc", oAcc, step)
                        writer.add_scalar(header + "/mAcc", mAcc, step)
                        writer.add_scalar(header + "/mIoU", mIoU, step)
                        writer.add_scalar(header + "/lr", self.optim.param_groups[0]["lr"], step)

            # ------------------------------
            #   GRADIENT + SCHEDULER UPDATE
            # ------------------------------

            if training:
                loss_norm = loss / self.gradient_accumulation_steps

                if self.fp16:
                    self.scaler.scale(loss_norm).backward()
                else:
                    loss_norm.backward()

                # ✔ 正确顺序：optimizer → zero_grad → scheduler → scaler.update()

                # 正常 accumulation step
                if (it + 1) % self.gradient_accumulation_steps == 0:
                    if self.fp16:
                        self.scaler.step(self.optim)
                        self.optim.zero_grad(set_to_none=True)
                        if self.scheduler is not None:
                            self.scheduler.step()
                        self.scaler.update()
                    else:
                        self.optim.step()
                        self.optim.zero_grad(set_to_none=True)
                        if self.scheduler is not None:
                            self.scheduler.step()

                # epoch 尾部补 step
                if (it + 1) == len(loader) and (it + 1) % self.gradient_accumulation_steps != 0:
                    if self.fp16:
                        self.scaler.step(self.optim)
                        self.optim.zero_grad(set_to_none=True)
                        if self.scheduler is not None:
                            self.scheduler.step()
                        self.scaler.update()
                    else:
                        self.optim.step()
                        self.optim.zero_grad(set_to_none=True)
                        if self.scheduler is not None:
                            self.scheduler.step()

        # Return metric
        if self.rank == 0 or self.rank is None:
            return mIoU
        else:
            return None

    def load_state(self, best=False):
        filename = self.path_to_ckpt
        filename += "/ckpt_best.pth" if best else "/ckpt_last.pth"
        rank = 0 if self.rank is None else self.rank
        ckpt = torch.load(filename, map_location=f"cuda:{rank}", weights_only=False)
        self.net.load_state_dict(ckpt["net"])
        if ckpt.get("optim"):
            self.optim.load_state_dict(ckpt["optim"])
        if self.scheduler is not None and ckpt.get("scheduler"):
            self.scheduler.load_state_dict(ckpt["scheduler"])
        if self.fp16 and ckpt.get("scaler"):
            self.scaler.load_state_dict(ckpt["scaler"])
        if ckpt.get("best_miou"):
            self.best_miou = ckpt["best_miou"]
        if ckpt.get("epoch") is not None:
            self.current_epoch = ckpt["epoch"] + 1
        print(f"Checkpoint loaded on cuda:{rank}")

    def save_state(self, best=False):
        if self.rank == 0 or self.rank is None:
            ck = {
                "epoch": self.current_epoch,
                "net": self.net.state_dict(),
                "optim": self.optim.state_dict(),
                "scheduler": self.scheduler.state_dict() if self.scheduler else None,
                "scaler": self.scaler.state_dict() if self.fp16 else None,
                "best_miou": self.best_miou,
            }
            filename = self.path_to_ckpt + ("/ckpt_best.pth" if best else "/ckpt_last.pth")
            torch.save(ck, filename)

    def train(self):
        for _ in range(self.current_epoch, self.max_epoch):
            self.one_epoch(training=True)
            miou = self.one_epoch(training=False)

            if miou is not None and miou > self.best_miou:
                self.best_miou = miou
                self.save_state(best=True)
                print(f"\n\n*** New best mIoU: {self.best_miou:.1f}.\n")

            self.save_state()
            self.current_epoch += 1

        if self.rank == 0 or self.rank is None:
            print("Finished Training")
