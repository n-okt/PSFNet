## PSFNet: Physics-guided Scalable and Flexible Network for All-in-One Image Restoration

This is the official PyTorch implementation of the paper

> **Abstract:** In recent years, many all-in-one image restoration methods capable of handling multiple degradation types have been proposed. However, most of them perform degradation removal by implicitly extracting degradation-specific physical features. Such implicit feature extraction can adversely affect the restoration performance for certain degradations, such as severe blur, suggesting that degradation-specific features are not sufficiently extracted in practice. To address this issue, methods that explicitly extract physical features of degradations have been proposed. However, these methods incorporate physical models into their network architectures, which limits their scalability and flexibility. In this study, we propose the Physics-guided Scalable and Flexible Network (PSFNet), which explicitly exploits physical features while maintaining high scalability and flexibility. PSFNet consists of a two-stage network architecture, in which the first-stage degradation parameter estimation network extracts physical features of degradations, and the second-stage degradation removal network performs image restoration using these features. In the degradation parameter estimation network, we introduce a Mixture of Experts (MoE) and a DegEstimator that computes expert mixing weights, enabling stable extraction of physical features in the presence of multiple degradation types. Furthermore, we introduce a cross-attention-based physical feature injection module into the degradation removal network. Experimental results demonstrate that PSFNet achieves better restoration performance than existing methods, with particularly significant improvements in image deblurring. Furthermore, we evaluate the scalability and flexibility of PSFNet and conduct comprehensive ablation studies on the methods and positions for injecting physical features.

## Overall pipeline of PSFNet
<p align="center">
  <img src = "./figures/Overall_pipeline.png" alt="Overall pipeline of PSFNet" width="800"> 

## :pushpin: Installation
```python
python 3.12.3
pytorch 2.9.0
cuda 13.0
```

Clone our repository and then install dependencies:
```bash
git clone https://github.com/n-okt/PSFNet.git
cd PSFNet
pip install -r requirements.txt
```

## :file_folder: Data Preparation

Please download the training and testing datasets for the five degradation types (haze, rain, noise, blur, and low-light) from the links below:

| Degradation | Training Dataset | Testing Dataset |
| :--- | :--- | :--- |
| **Haze (Dehazing)** | [RESIDE (OTS)](https://drive.google.com/file/d/13LBouXHNsMKyL5rEpnnpXer2RaBZ1Xwq/view) | [SOTS-Outdoor](https://drive.google.com/file/d/1P95bkgqy_MPnL_RnEyN9OzVWfwBDI2fU/view?usp=drive_link) |
| **Rain (Deraining)** | [Rain100L (Train)](https://drive.google.com/file/d/12ugQ-jKevGDSwbi0im5Uh6dLXZXISCou/view) | [Rain100L (Test)](https://drive.google.com/file/d/1a8hZIN5Kn5w5yWTWjuYWIf05MZA9DLbS/view?usp=drive_link) |
| **Noise (Denoising)** | [WED](https://drive.google.com/file/d/1O8k0hXHYn0FtIR7ABViwP1MksGtN0YGa/view) | [BSD68](https://drive.google.com/file/d/1MPHt-N3cIacHgxDVTGs7C1hC_YPZPql8/view?usp=drive_link) |
| **Blur (Deblurring)** | [GoPro (Train)](https://drive.google.com/file/d/1d7ga-ZE4iWTsW-CFnKpTsgWB4d6rHVru/view) | [GoPro (Test)](https://drive.google.com/file/d/1-iWPCr_E7q8uEqqpbMptbiiZ7IwEF3HC/view?usp=drive_link) |
| **Low-light (Enhancement)** | [LOL-v1 (Train)](https://drive.google.com/file/d/1P9tVjPp4G4jftG-9VhYv_0-kRpoZimlu/view) | [LOL-v1 (Test)](https://drive.google.com/file/d/1TQobHxdbmSRLlNu9Kj-vPFUQ8lRPOhVt/view?usp=drive_link) |

> **Note:**
> * For the training datasets, the download links and paths are reused from the official [MIRAGE](https://github.com/Amazingren/MIRAGE) repository.
> * Please comply with the original license of each dataset. They are restricted to academic use only.

Organize the downloaded datasets into the following directory structure (or update the dataset paths in the corresponding YAML configuration files under `config/`):

```text
../datasets/
├── Train/
│   ├── Dehaze/
│   ├── Derain/
│   ├── Denoise/
│   ├── Deblur/
│   │   ├── blur/
│   │   └── sharp/
│   └── Enhance/
│       ├── low/
│       └── gt/
└── Test/
    ├── Haze/SOTS/
    │   ├── input/
    │   └── target/
    ├── Rain/Rain100L/
    │   ├── input/
    │   └── target/
    ├── Noise/BSD68/
    ├── Blur/GoPro/
    │   ├── input/
    │   └── target/
    └── lowlight/LOL/
        ├── input/
        └── target/
```

## :rocket: Training

PSFNet is trained in two stages: first training the **Stage 1** degradation parameter estimation network, and then training the **Stage 2** degradation removal network with the Stage 1 weights frozen.

### Stage 1: Degradation Parameter Estimation Network

Before starting Stage 1 training, adjust the dataset paths, degradation classes, loss weights, and training hyperparameters in `config/train_stage1.yaml` as needed.

Run Stage 1 training with the following command:
```bash
python train_stage1.py --config config/train_stage1.yaml
```
Trained checkpoints will be saved to the directory specified by `checkpoint_dir` in `config/train_stage1.yaml` (default: `checkpoint/PSFNet_stage1/`).

### Stage 2: Degradation Removal Network

Before starting Stage 2 training, configure `config/train_stage2.yaml` as needed. In particular, make sure `stage1_checkpoint_path` points to the trained Stage 1 checkpoint (default: `./checkpoint/PSFNet_stage1/last.ckpt`).

Run Stage 2 training with the following command:
```bash
python train_stage2.py --config config/train_stage2.yaml
```
Trained checkpoints will be saved to the directory specified by `checkpoint_dir` in `config/train_stage2.yaml` (default: `checkpoint/PSFNet_stage2/`).

## :mag: Testing

Before evaluation, specify the trained model checkpoint (`checkpoint_path`), the number of degradation classes (`num_degs`), test dataset paths (`test_datasets`), and output directory (`output_path`) in `config/test.yaml`.

Run testing with the following command:
```bash
python test.py --config config/test.yaml
```
The restored images will be saved under `output_path`, and the evaluation metrics (PSNR, SSIM, and optionally LPIPS) for each task along with the overall average will be printed to the console.

## :wrench: Adding a New Degradation Type

PSFNet is designed to easily scale to new degradation types by implementing a corresponding **Head** (parameter estimator) and **Physical Model** (degradation simulator) in `heads_and_physical_models.py` and updating the YAML configuration files.

### 1. Define a Head and Physical Model

Open `heads_and_physical_models.py` and implement a new head class and physical model class inheriting from `nn.Module`:

* Both classes **must** define a `@staticmethod` method named `get_deg_class()` that returns an integer ID.
* This ID **must match** the degradation class ID specified under `degradation_classes` in your YAML configuration files (class IDs should be contiguous integers starting from `0`).
* The `config` argument in `__init__` receives the `phy_config` dictionary defined in `config/train_stage1.yaml`.
* For deep supervision across multiple decoder levels, the `forward(self, x, resolution)` method of each head class **must** upsample its output to the specified `resolution` (matching the input image size `(H, W)`), for example using `F.interpolate(out, size=resolution, mode='bilinear', align_corners=False)`. This ensures consistent spatial dimensions across all levels when applying the physical model and computing losses.

Below is a minimal example based on `NoiseHead` and `NoiseModel`:

```python
class CustomHead(nn.Module):
    def __init__(self, dim=32, config=None):
        super().__init__()
        self.head = nn.Conv2d(dim, 3, kernel_size=1, bias=False)

    @staticmethod
    def get_deg_class():
        return 6  # Must match the ID in `degradation_classes`

    def forward(self, x, resolution):
        out = self.head(x)
        return F.interpolate(out, size=resolution, mode='bilinear', align_corners=False)


class CustomModel(nn.Module):
    def __init__(self, config=None):
        super().__init__()

    @staticmethod
    def get_deg_class():
        return 6  # Must match CustomHead.get_deg_class()

    def forward(self, x, head_outs):
        return x + head_outs
```

### 2. Register the Head and Physical Model

After implementing both classes in `heads_and_physical_models.py`, register the head in `register_heads` and the physical model in `register_physical_models`:

```python
register_heads = [
    NoiseHead,
    RainHead,
    HazeHead,
    BlurHead,
    LowlightHead,
    SnowHead,
    CustomHead,  # Add your new head here
]

register_physical_models = [
    NoiseModel,
    RainModel,
    HazeModel,
    BlurModel,
    LowlightModel,
    SnowModel,
    CustomModel,  # Add your new physical model here
]
```

### 3. Update YAML Configuration Files

Finally, reflect the new degradation class in your configuration files under `config/`:

* **`config/train_stage1.yaml`**: Add the new class ID to `degradation_classes`, add its dataset entry under `datasets`, append the class ID to `deg_order`, and add its corresponding weight to `bce_pos_weight` (and optionally add custom parameters to `phy_config` or IDs to `deg_tv_loss`).
* **`config/train_stage2.yaml`**: Add the new class ID to `degradation_classes` and its dataset entry under `datasets`.
* **`config/test.yaml`**: Update `num_degs` to the total number of degradation classes and add the evaluation entry under `test_datasets`.
