import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Note: `config` receives the dictionary set in `phy_config` of the configuration file.
# Note: `get_deg_class` should match `degradation_classes` in the configuration file.

####################################### Head #######################################

class NoiseHead(nn.Module):
    def __init__(self, dim=32, config=None):
        super().__init__()
        self.head = nn.Conv2d(dim, 3, kernel_size=1, bias=False)

    @staticmethod
    def get_deg_class():
        return 0

    def forward(self, x, resolution):
        out = self.head(x)
        return F.interpolate(out, size=resolution, mode='bilinear', align_corners=False)

class RainHead(nn.Module):
    def __init__(self, dim=32, config=None):
        super().__init__()
        self.head = nn.Conv2d(dim, 3, kernel_size=1, bias=False)

    @staticmethod
    def get_deg_class():
        return 1

    def forward(self, x, resolution):
        out = self.head(x)
        return F.interpolate(out, size=resolution, mode='bilinear', align_corners=False)

class HazeHead(nn.Module):
    def __init__(self, dim=32, config=None):
        super().__init__()
        self.transmission_net = nn.Sequential(
            nn.Conv2d(dim, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        self.depth_net = nn.Sequential(
            nn.Conv2d(dim, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        
        self.atmos_global = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, 3, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        self.atmos_local = nn.Sequential(
            nn.Conv2d(dim, 3, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        self.atmos_mix_weight = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    @staticmethod
    def get_deg_class():
        return 2

    def forward(self, x, resolution):
        t_base = self.transmission_net(x)
        depth_map = self.depth_net(x)
        
        beta = 0.5
        t_depth_guided = t_base * torch.exp(-beta * depth_map)
        t_final = torch.clamp(t_depth_guided, min=0.2, max=1.0)
        
        global_A = self.atmos_global(x)
        local_A = self.atmos_local(x)
        mix_w = self.atmos_mix_weight(x)
        
        A = mix_w * global_A + (1.0 - mix_w) * local_A
        A = torch.clamp(A, 0.1, 0.9)

        out = torch.cat([t_final, A], dim=1)
        return F.interpolate(out, size=resolution, mode='bilinear', align_corners=False)

class BlurHead(nn.Module):
    def __init__(self, dim=32, config=None):
        super().__init__()
        self.blur_k_size = config["blur_k_size"]
        assert self.blur_k_size % 2 == 1, "blur_k_size must be an odd number"
        self.head = nn.Conv2d(dim, 3, kernel_size=1, bias=False)

    @staticmethod
    def get_deg_class():
        return 3

    def forward(self, x, resolution):
        raw_params = self.head(x)
        raw_params = F.interpolate(raw_params, size=resolution, mode='bilinear', align_corners=False)
        
        lengths = 1.0 + (self.blur_k_size - 1.0) * torch.sigmoid(raw_params[:, 0:1, :, :])
        angles = (2.0 * math.pi) * torch.sigmoid(raw_params[:, 1:2, :, :])
        curvatures = 0.1 * torch.sigmoid(raw_params[:, 2:3, :, :])
        return torch.cat([lengths, angles, curvatures], dim=1)

class LowlightHead(nn.Module):
    def __init__(self, dim=32, config=None):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(dim, 1, kernel_size=1, bias=False), 
            nn.Sigmoid()
        )

    @staticmethod
    def get_deg_class():
        return 4

    def forward(self, x, resolution):
        out = self.head(x)
        return F.interpolate(out, size=resolution, mode='bilinear', align_corners=False)

class SnowHead(nn.Module):
    def __init__(self, dim=32, config=None):
        super().__init__()
        self.head = nn.Conv2d(dim, 3, kernel_size=1, bias=False)

    @staticmethod
    def get_deg_class():
        return 5

    def forward(self, x, resolution):
        out = self.head(x)
        return F.interpolate(out, size=resolution, mode='bilinear', align_corners=False)

register_heads = [
    NoiseHead,
    RainHead,
    HazeHead,
    BlurHead,
    LowlightHead,
    SnowHead
]




####################################### Physical Model #######################################

class NoiseModel(nn.Module):
    def __init__(self, config=None):
        super().__init__()

    @staticmethod
    def get_deg_class():
        return 0

    def forward(self, x, head_outs):
        return x + head_outs

class RainModel(nn.Module):
    def __init__(self, config=None):
        super().__init__()

    @staticmethod
    def get_deg_class():
        return 1

    def forward(self, x, head_outs):
        return x + head_outs

class HazeModel(nn.Module):
    def __init__(self, config=None):
        super().__init__()

    @staticmethod
    def get_deg_class():
        return 2

    def forward(self, x, head_outs):
        t, A = torch.split(head_outs, [1, 3], dim=1)
        return x * t + A * (1.0 - t)

class BlurModel(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.blur_k_size = config["blur_k_size"]

    @staticmethod
    def get_deg_class():
        return 3

    def forward(self, x, head_outs):
        B, C, H, W = x.shape
        num_samples = self.blur_k_size 
        lengths, angles, curvatures = head_outs.chunk(3, dim=1)
        angles = angles % (2.0 * math.pi)
        cos_t = torch.cos(angles)
        sin_t = torch.sin(angles)
        
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device),
            torch.linspace(-1, 1, W, device=x.device),
            indexing='ij'
        )
        base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(B, -1, -1, -1) # [B, H, W, 2]

        t = torch.linspace(-1, 1, num_samples, device=x.device).view(1, num_samples, 1, 1)
        
        x_rot = t * (lengths / 2.0)
        y_rot = curvatures * (x_rot ** 2)
        dx = cos_t * x_rot - sin_t * y_rot  # [B, num_samples, H, W]
        dy = sin_t * x_rot + cos_t * y_rot
        
        dx_norm = dx * (2.0 / (W - 1.0))
        dy_norm = dy * (2.0 / (H - 1.0))
        
        offset_grid = torch.stack([dx_norm, dy_norm], dim=-1)
        current_grid = base_grid.unsqueeze(1) + offset_grid
        
        x_expanded = x.unsqueeze(1).expand(-1, num_samples, -1, -1, -1).reshape(B * num_samples, C, H, W)
        grid_expanded = current_grid.reshape(B * num_samples, H, W, 2)

        sampled = F.grid_sample(x_expanded, grid_expanded, mode='bilinear', padding_mode='reflection', align_corners=True)
        blurred_imgs = sampled.view(B, num_samples, C, H, W).mean(dim=1)
        return blurred_imgs 

class LowlightModel(nn.Module):
    def __init__(self, config=None):
        super().__init__()

    @staticmethod
    def get_deg_class():
        return 4

    def forward(self, x, head_outs):
        return x * head_outs 

class SnowModel(nn.Module):
    def __init__(self, config=None):
        super().__init__()

    @staticmethod
    def get_deg_class():
        return 5

    def forward(self, x, head_outs):
        return x + head_outs

register_physical_models = [
    NoiseModel,
    RainModel,
    HazeModel,
    BlurModel,
    LowlightModel,
    SnowModel
]