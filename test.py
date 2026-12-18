import os
import argparse
from pathlib import Path
from types import SimpleNamespace
import yaml

# Data processing
import numpy as np
from tqdm import tqdm

# PyTorch imports
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import lightning.pytorch as pl

# Third-party evaluation metrics
import lpips

# Local imports
from PSFNet_arch.stage2 import PSFNet_Stage2
from utils.dataset_utils import AnyIRTestDataset
from utils.val_utils import AverageMeter, compute_psnr_ssim
from utils.image_io import save_image_tensor
from utils.schedulers import LinearWarmupCosineAnnealingLR

# Set environment variables
os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"
os.environ["HYDRA_FULL_ERROR"] = "1"

if "SLURM_NTASKS" in os.environ:
    del os.environ["SLURM_NTASKS"]
    del os.environ["SLURM_JOB_NAME"]


class PSFNet_Stage2_Model(pl.LightningModule):
    def __init__(self, opt):
        super().__init__()
        self.net = PSFNet_Stage2(
            dim=opt.stage2_dim,
            stage1_dim=opt.stage1_dim,
            num_degs=opt.num_degs, 
            stage1_use_streams=opt.stage1_use_streams
            )
        self.loss_fn = nn.L1Loss()

    def forward(self, x):
        return self.net(x)

    def training_step(self, batch, batch_idx):
        ([clean_name, target_id], degrad_patch, clean_patch) = batch
        restored, _ = self.net(degrad_patch)
        loss = self.loss_fn(restored, clean_patch)
        self.log("train_loss", loss)
        return loss

    def lr_scheduler_step(self, scheduler, metric):
        scheduler.step(self.current_epoch)

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=2e-4)
        scheduler = LinearWarmupCosineAnnealingLR(optimizer=optimizer, warmup_epochs=15, max_epochs=150)
        return [optimizer], [scheduler]


class AnyIRTester:
    """Testing framework for AnyIR model."""

    def __init__(self, opt):
        self.opt = opt
        self.device = torch.device(f"cuda:{opt.cuda}" if torch.cuda.is_available() else "cpu")

        # Load model
        self.model = self._load_model()

        # Initialize LPIPS only if requested
        self.loss_fn_lpips = None
        if getattr(opt, "use_lpips", False):
            print("Initializing LPIPS for perceptual metrics...")
            self.loss_fn_lpips = lpips.LPIPS(net="alex").to(self.device)
            self.loss_fn_lpips.eval()

        # Create root output directory
        Path(opt.output_path).mkdir(exist_ok=True, parents=True)

    def _load_model(self):
        print(f"Loading checkpoint: {self.opt.checkpoint_path}")
        model = PSFNet_Stage2_Model.load_from_checkpoint(self.opt.checkpoint_path, opt=self.opt).to(self.device)
        model.eval()
        return model

    def _evaluate_dataset(self, dataloader, output_path=None):
        psnr_meter = AverageMeter()
        ssim_meter = AverageMeter()
        lpips_meter = AverageMeter() if self.loss_fn_lpips else None
        total_count = 0

        with torch.no_grad():
            for (names, degrad_patch, clean_patch) in tqdm(dataloader):
                name = names[0] if isinstance(names[0], str) else names[0][0]

                degrad_patch = degrad_patch.to(self.device)
                clean_patch = clean_patch.to(self.device)

                restored, _ = self.model(degrad_patch)

                temp_psnr, temp_ssim, N = compute_psnr_ssim(restored, clean_patch)
                psnr_meter.update(temp_psnr, N)
                ssim_meter.update(temp_ssim, N)
                total_count += N

                if self.loss_fn_lpips:
                    restored_lpips = restored.clamp(0, 1) * 2 - 1
                    clean_lpips = clean_patch.clamp(0, 1) * 2 - 1
                    lpips_value = self.loss_fn_lpips(restored_lpips, clean_lpips).mean().item()
                    lpips_meter.update(lpips_value, N)

                if output_path is not None:
                    save_image_tensor(restored, os.path.join(output_path, f"{name}.png"))

        metrics = {
            "psnr": psnr_meter.avg,
            "ssim": ssim_meter.avg,
            "count": total_count,
        }
        if self.loss_fn_lpips:
            metrics["lpips"] = lpips_meter.avg

        return metrics

    def run_all_tests(self):
        all_metrics = []
        num_workers = getattr(self.opt, "num_workers", 0)

        for cfg in self.opt.test_datasets:
            task_name = cfg["name"]
            print(f"\n<------ Testing {task_name} ------>")

            subdir = cfg.get("output_subdir", task_name)
            output_path = os.path.join(self.opt.output_path, subdir)
            Path(output_path).mkdir(exist_ok=True, parents=True)

            dataset = AnyIRTestDataset(cfg)
            testloader = DataLoader(
                dataset,
                batch_size=1,
                pin_memory=True,
                shuffle=False,
                num_workers=num_workers,
            )

            metrics = self._evaluate_dataset(testloader, output_path)

            result_str = f"{task_name}: PSNR: {metrics['psnr']:.2f}, SSIM: {metrics['ssim']:.4f}"
            if "lpips" in metrics:
                result_str += f", LPIPS: {metrics['lpips']:.4f}"
            print(result_str)

            metrics["name"] = task_name
            metrics["include_in_avg"] = cfg.get("include_in_avg", True)
            all_metrics.append(metrics)

        self._print_overall_average(all_metrics)

    def _print_overall_average(self, all_metrics):
        filtered = [m for m in all_metrics if m.get("include_in_avg", True)]
        if not filtered:
            print("\n<------ Overall Average ------>\nNo runs selected for averaging.")
            return

        run_count = len(filtered)
        avg_psnr = sum(m["psnr"] for m in filtered) / run_count
        avg_ssim = sum(m["ssim"] for m in filtered) / run_count

        included_names = ", ".join(m["name"] for m in filtered)
        summary = (
            f"\n<------ Overall Average ({run_count} runs: {included_names}) ------>\n"
            f"Average: PSNR: {avg_psnr:.2f}, SSIM: {avg_ssim:.4f}"
        )

        lpips_values = [m["lpips"] for m in filtered if "lpips" in m]
        if lpips_values:
            avg_lpips = sum(lpips_values) / len(lpips_values)
            summary += f", LPIPS: {avg_lpips:.4f}"

        print(summary)


def load_test_options():
    parser = argparse.ArgumentParser(description="AnyIR testing script")
    parser.add_argument("--config", type=str, required=True, help="Path to test YAML config file.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    return SimpleNamespace(**cfg)


def main():
    opt = load_test_options()

    # Set random seeds for reproducibility
    np.random.seed(0)
    torch.manual_seed(0)

    if torch.cuda.is_available():
        torch.cuda.set_device(opt.cuda)

    if "AnyIR" in opt.trainset:
        tester = AnyIRTester(opt)
        tester.run_all_tests()
    else:
        raise ValueError(f"Unknown dataset: {opt.trainset}")


if __name__ == "__main__":
    main()