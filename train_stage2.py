import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from utils.loss_utils import FFTLoss

from utils.dataset_utils import AnyIRTrainDataset
from PSFNet_arch.stage2 import PSFNet_Stage2
from utils.schedulers import LinearWarmupCosineAnnealingLR
from utils.load_options import options as opt

os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"
os.environ["HYDRA_FULL_ERROR"] = "1"

if "SLURM_NTASKS" in os.environ:
    del os.environ["SLURM_NTASKS"]
    del os.environ["SLURM_JOB_NAME"]

import lightning.pytorch as pl
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint


class PSFNet_Stage2_Model(pl.LightningModule):
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.net = PSFNet_Stage2(
            num_degs=opt.num_degs,
            dim=opt.stage2_dim,
            stage1_dim=opt.stage1_dim,
            stage1_use_streams=opt.stage1_use_streams
        )
        self.load_stage1_checkpoints()

        self.loss_fn = nn.L1Loss()
        self.aux_fn = FFTLoss(loss_weight=opt.fft_loss_weight)

    def load_stage1_checkpoints(self):
        print(f"Loading Stage1 checkpoint from: {self.opt.stage1_checkpoint_path}")

        head_keywords = ('all_heads', 'noise_heads', 'rain_heads', 'haze_heads', 'blur_heads', 'lowlight_heads', 'snow_heads')

        target_module = self.net.stage1
        device = next(target_module.parameters()).device

        checkpoint = torch.load(self.opt.stage1_checkpoint_path, map_location=device)
        state_dict = checkpoint.get('state_dict', checkpoint)

        fixed_state_dict = {}
        for k, v in state_dict.items():
            new_key = k
            if new_key.startswith('module.'):
                new_key = new_key[7:]
                
            if new_key.startswith('net.'):
                new_key = new_key[4:]
            elif 'state_dict' in checkpoint:
                continue

            if any(head_kw in new_key for head_kw in head_keywords):
                continue
            fixed_state_dict[new_key] = v

        output = target_module.load_state_dict(fixed_state_dict, strict=False)
        real_missing_keys = [k for k in output.missing_keys if not any(hk in k for hk in head_keywords)]

        if len(real_missing_keys) > 0:
            print(f"\tWARNING: {len(real_missing_keys)} unexpected missing keys detected in Stage1!")
            for mk in real_missing_keys:
                print(f"\t  - {mk}")
        else:
            print("\t-> Successfully loaded weights for Stage1 (heads excluded).")

        # Freeze Stage1
        for param in target_module.parameters():
            param.requires_grad = False
        target_module.eval()
        print("\t-> Successfully froze weights for Stage1.")

    def forward(self, x):
        return self.net(x)

    def training_step(self, batch, batch_idx):
        ([clean_name, target_id], degrad_patch, clean_patch) = batch
        restored, loss_ctr_spd = self.net(degrad_patch)

        loss = self.loss_fn(restored, clean_patch)
        aux_loss = self.aux_fn(restored, clean_patch)
        total_loss = loss + aux_loss + loss_ctr_spd

        self.log("total_loss", total_loss)
        self.log("reconstruction_loss", loss)
        self.log("aux_loss", aux_loss)
        self.log("loss_reg", loss_ctr_spd)

        return total_loss

    def lr_scheduler_step(self, scheduler, metric):
        scheduler.step(self.current_epoch)

    def configure_optimizers(self):
        trainable_params = filter(lambda p: p.requires_grad, self.parameters())
        optimizer = optim.AdamW(trainable_params, lr=self.opt.lr)
        scheduler = LinearWarmupCosineAnnealingLR(
            optimizer=optimizer,
            warmup_epochs=15,
            max_epochs=self.opt.epochs
        )
        return [optimizer], [scheduler]


def main():
    print("Options")
    print(opt)

    logger = TensorBoardLogger(save_dir="logs/")
    model = PSFNet_Stage2_Model(opt)

    checkpoint_callback = ModelCheckpoint(
        dirpath=opt.checkpoint_dir,
        filename="{epoch}",
        every_n_epochs=50,
        save_top_k=-1,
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

    strategy = "ddp_find_unused_parameters_true" if opt.num_gpus >= 2 else "auto"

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