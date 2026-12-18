# ------------------------------------------------------------------------
# PSFNet-Stage1: Degradation Parameter Estimation Network
#
# Modified from NAFNet (https://github.com/megvii-research/NAFNet/tree/main)
# ------------------------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F

from heads_and_physical_models import register_heads

class ConditionalSequential(nn.Sequential):
    def forward(self, x, weights):
        for module in self:
            x = module(x, weights)
        return x

class LayerNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        ctx.eps = eps
        N, C, H, W = x.size()
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + eps).sqrt()
        ctx.save_for_backward(y, var, weight)
        y = weight.view(1, C, 1, 1) * y + bias.view(1, C, 1, 1)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        eps = ctx.eps

        N, C, H, W = grad_output.size()
        y, var, weight = ctx.saved_variables
        g = grad_output * weight.view(1, C, 1, 1)
        mean_g = g.mean(dim=1, keepdim=True)

        mean_gy = (g * y).mean(dim=1, keepdim=True)
        gx = 1. / torch.sqrt(var + eps) * (g - y * mean_gy - mean_g)
        return gx, (grad_output * y).sum(dim=3).sum(dim=2).sum(dim=0), grad_output.sum(dim=3).sum(dim=2).sum(
            dim=0), None

class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super(LayerNorm2d, self).__init__()
        self.register_parameter('weight', nn.Parameter(torch.ones(channels)))
        self.register_parameter('bias', nn.Parameter(torch.zeros(channels)))
        self.eps = eps

    def forward(self, x):
        return LayerNormFunction.apply(x, self.weight, self.bias, self.eps)

class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class NAFBlock(nn.Module):
    def __init__(self, c, dw_channel):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=c, out_channels=dw_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv2 = nn.Conv2d(in_channels=dw_channel, out_channels=dw_channel, kernel_size=3, padding=1, stride=1, groups=dw_channel,
                               bias=True)
        self.conv3 = nn.Conv2d(in_channels=dw_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        
        # Simplified Channel Attention
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels=dw_channel // 2, out_channels=dw_channel // 2, kernel_size=1, padding=0, stride=1,
                      groups=1, bias=True),
        )

        # SimpleGate
        self.sg = SimpleGate()

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        return x

class Block(nn.Module):
    def __init__(self, c, num_degs, DW_Expand=2, FFN_Expand=2, drop_out_rate=0., use_streams=False):
        super().__init__()
        dw_channel = c * DW_Expand
        self.experts = nn.ModuleList([
            NAFBlock(c, dw_channel) for _ in range(num_degs)
        ])

        ffn_channel = FFN_Expand * c
        self.ffn = nn.Sequential(
            nn.Conv2d(c, ffn_channel, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(ffn_channel, c, kernel_size=1)
        )
        
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)

        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        
        self.use_streams = use_streams
        if self.use_streams:
            self._stream_cache = {}

    def forward(self, inp, weights, eps=1e-5):
        x = inp
        
        assert len(self.experts) == weights.shape[1]
        
        x = self.norm1(x)

        if self.use_streams and x.is_cuda:
            device = x.device
            current_stream = torch.cuda.current_stream(device=device)
            
            if device not in self._stream_cache:
                self._stream_cache[device] = [torch.cuda.Stream(device=device) for _ in range(len(self.experts))]
            
            streams = self._stream_cache[device]
            expert_outputs = []

            for i, expert in enumerate(self.experts):
                streams[i].wait_stream(current_stream)
                with torch.cuda.stream(streams[i]):
                    out = expert(x) * weights[:, i].unsqueeze(1)
                    expert_outputs.append(out)

            for stream in streams:
                current_stream.wait_stream(stream)

            x = sum(expert_outputs)
        else:

            out = torch.zeros_like(x)
            for i, expert in enumerate(self.experts):
                out = out + expert(x) * weights[:, i].unsqueeze(1)
            x = out

        x = self.dropout1(x)
        y = inp + x * self.beta

        x = self.ffn(self.norm2(y))
        x = self.dropout2(x)
        return y + x * self.gamma


class DegEstimator(nn.Module):
    def __init__(self, img_channel, width, num_degs, channel_expand=4):
        super().__init__()
 
        chan = width * channel_expand

        self.space_intro = nn.Sequential(
            nn.Conv2d(img_channel, width, kernel_size=3, padding=1, stride=1),
            LayerNorm2d(width)
        )
        self.space_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(width, chan, kernel_size=3, padding=d, dilation=d),
                nn.GELU(),
                nn.AdaptiveAvgPool2d(1)
            ) for d in [1, 2, 4]
        ])
        self.space_mix = nn.Linear(chan * 3, chan)

        self.freq_mlps = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(1),
                nn.Linear(img_channel, chan),
                nn.GELU(),
                nn.Linear(chan, chan)
            ) for _ in range(3)
        ])
        self.freq_mix = nn.Linear(chan * 3, chan)

        self.head = nn.Sequential(
            nn.Linear(chan*2, chan),
            nn.GELU(),
            nn.Linear(chan, num_degs)
        )

        self.register_buffer('cached_masks', None, persistent=False)
        self.cached_shape = None

    def create_masks(self, H, W, device, low_bound=0.08, high_bound=0.25):
        if self.cached_shape == (H, W) and self.cached_masks is not None:
            return self.cached_masks

        f_h = torch.fft.fftfreq(H).abs().to(device)
        f_w = torch.fft.rfftfreq(W).to(device)
        F_H, F_W = torch.meshgrid(f_h, f_w, indexing='ij')

        radius = torch.sqrt(F_H**2 + F_W**2)
        low_pass  = (radius <= low_bound)
        high_pass = (radius > high_bound)
        mid_pass  = ((radius > low_bound) & (radius <= high_bound))
        masks = torch.cat([
            low_pass.float().unsqueeze(0).unsqueeze(0), 
            mid_pass.float().unsqueeze(0).unsqueeze(0), 
            high_pass.float().unsqueeze(0).unsqueeze(0)
        ], dim=0)

        self.cached_shape = (H, W)
        self.cached_masks = masks
        return masks

    def forward(self, x):
        _, _, H, W = x.shape

        x_space = self.space_intro(x)
        x_space = [conv(x_space).flatten(1) for conv in self.space_convs]
        x_space = self.space_mix(torch.cat(x_space, dim=1))

        masks = self.create_masks(H, W, x.device)
        x_freq = torch.abs(torch.fft.rfft2(x, norm='forward'))
        x_freq = torch.log1p(x_freq)
        x_freq = [mlp(x_freq * mask) for mlp, mask in zip(self.freq_mlps, masks)]
        x_freq = self.freq_mix(torch.cat(x_freq, dim=1))

        x = torch.cat([x_space, x_freq], dim=1)
        logits = self.head(x)
        return logits, torch.sigmoid(logits)

class PSFNet_Stage1(nn.Module):
    def __init__(self, img_channel=3, width=32, middle_blk_num=1, enc_blk_nums=[1,1,1], dec_blk_nums=[1,1,1],
                num_degs=None, deg_order=[], phy_config=None, connect_mainnet=False, use_streams=False):
        super().__init__()

        self.connect_mainnet = connect_mainnet
        
        self.intro = nn.Conv2d(in_channels=img_channel, out_channels=width, kernel_size=3, padding=1, stride=1, groups=1,
                              bias=True)
        self.deg_estimator = DegEstimator(img_channel, width, num_degs)

        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.middle_blks = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()

        if not connect_mainnet:
            registered_head_ids = [h.get_deg_class() for h in register_heads]
            assert len(registered_head_ids) == len(set(registered_head_ids)), \
                f"Duplicate deg_class IDs found in register_heads: {registered_head_ids}"

            missing_head_ids = set(deg_order) - set(registered_head_ids)
            assert not missing_head_ids, \
                f"Head(s) for deg_class ID(s) {sorted(missing_head_ids)} not found in register_heads."

            self.register_head_class = [
                head_class for head_class in register_heads if head_class.get_deg_class() in deg_order
            ]
            self.all_heads = nn.ModuleList([
                nn.ModuleList() for _ in range(len(self.register_head_class))
            ])
            self.phy_config = phy_config

        chan = width
        for num in enc_blk_nums:
            self.encoders.append(
                ConditionalSequential(
                    *[Block(chan, num_degs, use_streams=use_streams) for _ in range(num)]
                )
            )
            self.downs.append(
                nn.Conv2d(chan, 2*chan, 2, 2)
            )
            chan = chan * 2

        self.middle_blks = \
            ConditionalSequential(
                *[Block(chan, num_degs, use_streams=use_streams) for _ in range(middle_blk_num)]
            )

        for num in dec_blk_nums:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, 1, bias=False),
                    nn.PixelShuffle(2)
                )
            )
            chan = chan // 2
            self.decoders.append(
                ConditionalSequential(
                    *[Block(chan, num_degs, use_streams=use_streams) for _ in range(num)]
                )
            )
            if not self.connect_mainnet: 
                self.set_heads(chan)

        self.padder_size = 2 ** len(self.encoders)

    def set_heads(self, chan):
        for heads, head_class in zip(self.all_heads, self.register_head_class):
            heads.append(head_class(chan, self.phy_config))

    def forward(self, inp, de_id=None):
        B, C, H, W = inp.shape
        inp = self.check_image_size(inp)

        x = self.intro(inp)
        logits, weights = self.deg_estimator(inp)
        weights = weights.unsqueeze(-1).unsqueeze(-1)

        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x, weights)
            encs.append(x)
            x = down(x)

        x = self.middle_blks(x, weights)

        outs = []
        for level_id, (decoder, up, enc_skip) in enumerate(zip(self.decoders, self.ups, encs[::-1])):
            x = up(x)
            x = x + enc_skip
            x = decoder(x, weights)
            if self.connect_mainnet:
                outs.append(x[:, :, :H, :W])
            else:
                outs.append(self.apply_heads(x, de_id, level_id, resolution=(H, W)))

        return outs, logits

    def apply_heads(self, x, de_id, level_id, resolution):
        all_outs = {}
        for heads in self.all_heads:
            head = heads[level_id]
            target_id = head.get_deg_class()
            mask = (de_id == target_id)
            if mask.any():
                out = head(x[mask], resolution)
                all_outs[target_id] = out
        return all_outs

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h))
        return x