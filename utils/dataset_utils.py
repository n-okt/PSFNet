import os
import random
import copy
import glob
import numpy as np
from PIL import Image

from torch.utils.data import Dataset
from torchvision.transforms import ToPILImage, Compose, RandomCrop, ToTensor
import torch

from utils.image_utils import random_augmentation, crop_img
from utils.degradation_utils import Degradation


class AnyIRTrainDataset(Dataset):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.D = Degradation(args)
        self.samples = []

        self.loaders = {
            "synthetic_noise": self._load_synthetic_noise,
            "paired_dir":      self._load_paired_dir,
            "rain_txt":        self._load_rain_txt,
            "haze_txt":        self._load_haze_txt,
        }

        self._build_samples()

        self.crop_transform = Compose([
            ToPILImage(),
            RandomCrop(args.patch_size),
        ])
        self.toTensor = ToTensor()

    def _build_samples(self):
        class_to_id = self.args.degradation_classes

        for cfg in self.args.datasets:
            deg_class = cfg["corresponding_deg_class"]
            if deg_class not in class_to_id:
                raise ValueError(
                    f"Unknown degradation class '{deg_class}' in dataset '{cfg['name']}'. "
                    f"Available classes: {list(class_to_id.keys())}"
                )

            target_id = class_to_id[deg_class]
            loader_fn = self.loaders[cfg["mode"]]

            items = loader_fn(cfg, target_id)
            repeat = cfg.get("repeat", 1)
            self.samples.extend(items * repeat)
            print(f"Loaded {cfg['name']} ({deg_class} -> target_id={target_id}): {len(items) * repeat} samples")

        print(f"Total samples: {len(self.samples)}")

    def _load_synthetic_noise(self, cfg, target_id):
        with open(cfg["list_file"]) as f:
            ref_names = {line.strip() for line in f}
        
        items = []
        for name in os.listdir(cfg["root"]):
            if name in ref_names:
                items.append({
                    "clean_path": os.path.join(cfg["root"], name),
                    "degrad_path": None,
                    "target_id": target_id,
                    "sigma": cfg["sigma"],
                })
        return items

    def _load_paired_dir(self, cfg, target_id):
        in_dir = os.path.join(cfg["root"], cfg["input_dir"])
        gt_dir = os.path.join(cfg["root"], cfg["gt_dir"])
        return [
            {
                "clean_path": os.path.join(gt_dir, name),
                "degrad_path": os.path.join(in_dir, name),
                "target_id": target_id,
            }
            for name in os.listdir(in_dir)
        ]

    def _load_rain_txt(self, cfg, target_id):
        with open(cfg["list_file"]) as f:
            paths = [os.path.join(cfg["root"], line.strip()) for line in f]
        return [
            {
                "degrad_path": p,
                "clean_path": p.split("rainy")[0] + "gt/norain-" + p.split("rain-")[-1],
                "target_id": target_id,
            }
            for p in paths
        ]

    def _load_haze_txt(self, cfg, target_id):
        with open(cfg["list_file"]) as f:
            paths = [os.path.join(cfg["root"], line.strip()) for line in f]
        items = []
        for p in paths:
            dir_name = p.split("synthetic")[0] + "original/"
            name = os.path.basename(p).split("_")[0]
            ext = os.path.splitext(p)[1]
            items.append({
                "degrad_path": p,
                "clean_path": dir_name + name + ext,
                "target_id": target_id,
            })
        return items

    def __getitem__(self, idx):
        sample = self.samples[idx]
        target_id = sample["target_id"]
        clean_name = os.path.splitext(os.path.basename(sample["clean_path"]))[0]

        clean_img = crop_img(np.array(Image.open(sample["clean_path"]).convert("RGB")), base=16)

        if sample["degrad_path"] is None:
            clean_patch = np.array(self.crop_transform(clean_img))
            clean_patch = random_augmentation(clean_patch)[0]
            degrad_patch, _ = self.D._add_gaussian_noise(clean_patch, sigma=sample["sigma"])
        else:
            degrad_img = crop_img(np.array(Image.open(sample["degrad_path"]).convert("RGB")), base=16)
            degrad_patch, clean_patch = random_augmentation(*self._crop_patch(degrad_img, clean_img))

        return [clean_name, target_id], self.toTensor(degrad_patch), self.toTensor(clean_patch)

    def _crop_patch(self, img_1, img_2):
        H, W = img_1.shape[:2]
        ind_H = random.randint(0, H - self.args.patch_size)
        ind_W = random.randint(0, W - self.args.patch_size)
        return (
            img_1[ind_H:ind_H + self.args.patch_size, ind_W:ind_W + self.args.patch_size],
            img_2[ind_H:ind_H + self.args.patch_size, ind_W:ind_W + self.args.patch_size],
        )

    def __len__(self):
        return len(self.samples)


class AnyIRTestDataset(Dataset):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.mode = cfg["mode"]
        self.sigma = cfg.get("sigma", None)
        self.toTensor = ToTensor()
        self.samples = self._build_samples()

    def _add_gaussian_noise(self, clean_img):
        noise = np.random.randn(*clean_img.shape)
        return np.clip(clean_img + noise * self.sigma, 0, 255).astype(np.uint8)

    def _resolve_gt_name(self, filename, rule):
        if rule == "same_name":
            return filename
        elif rule == "split_underscore":
            return filename.split("_")[0]
        elif rule == "split_underscore_png":
            return filename.split("_")[0] + ".png"
        raise ValueError(f"Unknown gt_rule: {rule}")

    def _build_samples(self):
        samples = []
        root = self.cfg["root"]

        if self.mode == "synthetic_noise":
            for name in sorted(os.listdir(root)):
                samples.append({
                    "clean_path": os.path.join(root, name),
                    "degrad_path": None,
                })
        elif self.mode == "paired_dir":
            in_dir = os.path.join(root, self.cfg.get("input_dir", "input"))
            gt_dir = os.path.join(root, self.cfg.get("gt_dir", "target"))
            gt_rule = self.cfg.get("gt_rule", "same_name")

            for name in sorted(os.listdir(in_dir)):
                gt_name = self._resolve_gt_name(name, gt_rule)
                samples.append({
                    "degrad_path": os.path.join(in_dir, name),
                    "clean_path": os.path.join(gt_dir, gt_name),
                })
        else:
            raise ValueError(f"Unknown test dataset mode: {self.mode}")

        return samples

    def __getitem__(self, idx):
        sample = self.samples[idx]
        clean_img = crop_img(np.array(Image.open(sample["clean_path"]).convert("RGB")), base=16)

        if sample["degrad_path"] is None:
            degrad_img = self._add_gaussian_noise(clean_img)
            img_name = os.path.splitext(os.path.basename(sample["clean_path"]))[0]
        else:
            degrad_img = crop_img(np.array(Image.open(sample["degrad_path"]).convert("RGB")), base=16)
            if self.sigma is not None:
                degrad_img = self._add_gaussian_noise(degrad_img)
            img_name = os.path.splitext(os.path.basename(sample["degrad_path"]))[0]

        return [img_name], self.toTensor(degrad_img), self.toTensor(clean_img)

    def __len__(self):
        return len(self.samples)