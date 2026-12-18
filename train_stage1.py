import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from utils.loss_utils import FFTLoss

from utils.dataset_utils import AnyIRTrainDataset
from PSFNet_arch.stage1 import PSFNet_Stage1
from utils.schedulers import LinearWarmupCosineAnnealingLR
import wandb
from utils.load_options import options as opt

os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"
os.environ["HYDRA_FULL_ERROR"] = "1"

if "SLURM_NTASKS" in os.environ:
    # Remove SLURM env variables to avoid issues with Lightning
    del os.environ["SLURM_NTASKS"]
    del os.environ["SLURM_JOB_NAME"]

import lightning.pytorch as pl
from lightning.pytorch.loggers import WandbLogger, TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint

from heads_and_physical_models import register_physical_models


class PSFNet_Stage1_Model(pl.LightningModule):
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.net = PSFNet_Stage1(
            num_degs=opt.num_degs,
            width=opt.dim,
            deg_order=opt.deg_order,
            phy_config=opt.phy_config,
            use_streams=opt.stage1_use_streams
        )
        self.l1_loss = nn.L1Loss(reduction='none')
        self.fft_loss = FFTLoss(loss_weight=opt.fft_loss_weight)
        self.bce_weight = 0.1
        self.tv_weight = 0.05

        level_weight = torch.tensor(opt.level_weight).view(-1, 1, 1, 1, 1)
        assert len(self.net.encoders) == level_weight.shape[0], "The number of level_weight must match the number of network levels."

        assert len(opt.bce_pos_weight) == opt.num_degs, "Set bce_pos_weight to match the number of degradations."
        self.bce_loss = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(opt.bce_pos_weight)
        )

        # Check for duplicate IDs in register_physical_models
        registered_model_ids = [m.get_deg_class() for m in register_physical_models]
        assert len(registered_model_ids) == len(set(registered_model_ids)), \
            f"Duplicate deg_class IDs found in register_physical_models: {registered_model_ids}"

        # Check consistency of deg_order and degradation_classes in YAML
        assert len(opt.deg_order) == len(set(opt.deg_order)), \
            f"Duplicate IDs found in deg_order: {opt.deg_order}"
        assert set(opt.degradation_classes.values()) == set(opt.deg_order), \
            f"Mismatch between degradation_classes ({sorted(opt.degradation_classes.values())}) and deg_order ({sorted(opt.deg_order)})."
        assert set(opt.degradation_classes.values()) == set(range(opt.num_degs)), \
            f"degradation_classes IDs must be contiguous from 0 to {opt.num_degs - 1}, got {sorted(opt.degradation_classes.values())}."

        # Check for missing physical models required by deg_order
        missing_model_ids = set(opt.deg_order) - set(registered_model_ids)
        assert not missing_model_ids, \
            f"Physical model(s) for deg_class ID(s) {sorted(missing_model_ids)} not found in register_physical_models."

        model_map = {m.get_deg_class(): m for m in register_physical_models}
        self.all_physical_models = nn.ModuleList([
            model_map[curr_id](opt.phy_config) for curr_id in opt.deg_order
        ])

        self.register_buffer('level_weight', level_weight, persistent=False)

        self.all_physical_models = nn.ModuleList()
        for curr_id in opt.deg_order:
            for physical_model in register_physical_models:
                if curr_id == physical_model.get_deg_class():
                    self.all_physical_models.append(physical_model(opt.phy_config))
                    break

        assert len(self.all_physical_models) == len(opt.deg_order), "Some IDs in deg_order were not found in register_physical_models."
        assert set(opt.degradation_classes.values()).issubset(set(opt.deg_order)), "deg_order must cover all target IDs in degradation_classes."

    def forward(self, x, target_id=None):
        return self.net(x, target_id)

    def training_step(self, batch, batch_idx):
        ([clean_name, target_id], degrad_patch, clean_patch) = batch

        head_outs, logits = self.net(degrad_patch, target_id)

        num_levels = len(head_outs)
        degrad_patch = degrad_patch.repeat(num_levels, 1, 1, 1)
        reconstructed_deg_img = clean_patch.repeat(num_levels, 1, 1, 1).requires_grad_(True).clone()
        target_id_repeated = target_id.clone().detach().to(reconstructed_deg_img.device).repeat(num_levels)

        loss_tv = 0.0
        for physical_model in self.all_physical_models:
            model_target_id = physical_model.get_deg_class()
            mask = (target_id_repeated == model_target_id)
            if mask.any():
                curr_head_outs = [out[model_target_id] for out in head_outs]
                curr_head_outs = torch.cat(curr_head_outs, dim=0)
                reconstructed_deg_img[mask] = physical_model(reconstructed_deg_img[mask], curr_head_outs)
                if model_target_id in self.opt.deg_tv_loss:
                    t_map = curr_head_outs[:, 0, :, :]
                    tv_h = torch.abs(t_map[:, 1:, :] - t_map[:, :-1, :]).mean()
                    tv_w = torch.abs(t_map[:, :, 1:] - t_map[:, :, :-1]).mean()
                    loss_tv = loss_tv + (tv_h + tv_w) * self.tv_weight

        loss_l1 = self.l1_loss(reconstructed_deg_img, degrad_patch)
        loss_l1 = loss_l1.view(num_levels, -1, *loss_l1.shape[1:])
        loss_l1 = (loss_l1 * self.level_weight).mean()

        fft_loss = self.fft_loss(reconstructed_deg_img, degrad_patch)

        target_id_one_hot = F.one_hot(target_id, num_classes=self.opt.num_degs)
        loss_bce = self.bce_loss(logits, target_id_one_hot.float()) * self.bce_weight

        total_loss = loss_l1 + loss_bce + fft_loss + loss_tv

        # Logging to TensorBoard (if installed) by default
        self.log("total_loss", total_loss)
        self.log("L1 loss", loss_l1)
        self.log("FFT loss", fft_loss)
        self.log("BCE loss", loss_bce)
        if isinstance(loss_tv, torch.Tensor):
            self.log("TV loss (t)", loss_tv)
        return total_loss

    def lr_scheduler_step(self, scheduler, metric):
        scheduler.step(self.current_epoch)
        lr = scheduler.get_lr()

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=self.opt.lr)
        scheduler = LinearWarmupCosineAnnealingLR(optimizer=optimizer, warmup_epochs=15, max_epochs=self.opt.epochs)

        return [optimizer], [scheduler]


def main():
    print("Options")
    print(opt)

    logger = TensorBoardLogger(save_dir="logs/")

    model = PSFNet_Stage1_Model(opt)

    checkpoint_callback = ModelCheckpoint(
        dirpath=opt.checkpoint_dir,
        filename="{epoch}",
        save_top_k=0,
        save_last=True
    )

    if "AnyIR" in opt.trainset:
        trainset = AnyIRTrainDataset(opt)
    else:
        raise ValueError(f"Unknown trainset: {opt.trainset}")

    trainloader = DataLoader(
        trainset,
        batch_size=opt.batch_size,
        pin_memory=True,
        shuffle=True,
        drop_last=True,
        num_workers=opt.num_workers
    )

    if opt.num_gpus >= 2:
        strategy = "ddp_find_unused_parameters_true"
    else:
        strategy = "auto"

    trainer = pl.Trainer(
        max_epochs=opt.epochs,
        accelerator="gpu",
        devices=opt.num_gpus,
        strategy=strategy,
        logger=logger,
        callbacks=[checkpoint_callback],
        accumulate_grad_batches=opt.accumulate_grad_batches
    )

    trainer.fit(
        model=model,
        train_dataloaders=trainloader
    )


if __name__ == '__main__':
    main()