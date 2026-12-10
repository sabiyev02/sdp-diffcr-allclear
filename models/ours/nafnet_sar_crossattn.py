import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
import math
from abc import abstractmethod

class EmbedBlock(nn.Module):
    """
    Any module where forward() takes embeddings as a second argument.
    """

    @abstractmethod
    def forward(self, x, emb):
        """
        Apply the module to `x` given `emb` embeddings.
        """


class EmbedSequential(nn.Sequential, EmbedBlock):
    """
    A sequential module that passes embeddings to the children that
    support it as an extra input.
    """

    def forward(self, x, emb):
        for layer in self:
            if isinstance(layer, EmbedBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x

def gamma_embedding(gammas, dim, max_period=10000):
    """
    Create sinusoidal timestep embeddings.
    :param gammas: a 1-D Tensor of N indices, one per batch element.
                      These may be fractional.
    :param dim: the dimension of the output.
    :param max_period: controls the minimum frequency of the embeddings.
    :return: an [N x dim] Tensor of positional embeddings.
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0,
                                             end=half, dtype=torch.float32) / half
    ).to(device=gammas.device)
    args = gammas[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat(
            [embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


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

class CondNAFBlock(nn.Module):
    def __init__(self, c, DW_Expand=2, FFN_Expand=2, drop_out_rate=0.):
        super().__init__()
        dw_channel = c * DW_Expand
        self.conv1 = nn.Conv2d(in_channels=c, out_channels=dw_channel,
                               kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv2 = nn.Conv2d(in_channels=dw_channel, out_channels=dw_channel, kernel_size=3, padding=1, stride=1, groups=dw_channel,
                               bias=True)
        self.conv3 = nn.Conv2d(in_channels=dw_channel // 2, out_channels=c,
                               kernel_size=1, padding=0, stride=1, groups=1, bias=True)

        # Simplified Channel Attention
        # self.sca = nn.Sequential(
        #     nn.AdaptiveAvgPool2d(1),
        #     nn.Conv2d(in_channels=dw_channel // 2, out_channels=dw_channel // 2, kernel_size=1, padding=0, stride=1,
        #               groups=1, bias=True),
        # )
        self.sca_avg = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels=dw_channel // 4, out_channels=dw_channel // 4, kernel_size=1, padding=0, stride=1,
                      groups=1, bias=True),
        )
        self.sca_max = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            nn.Conv2d(in_channels=dw_channel // 4, out_channels=dw_channel // 4, kernel_size=1, padding=0, stride=1,
                      groups=1, bias=True),
        )

        # SimpleGate
        self.sg = SimpleGate()

        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(in_channels=c, out_channels=ffn_channel,
                               kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv5 = nn.Conv2d(in_channels=ffn_channel // 2, out_channels=c,
                               kernel_size=1, padding=0, stride=1, groups=1, bias=True)

        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)

        self.dropout1 = nn.Dropout(
            drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.dropout2 = nn.Dropout(
            drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros(
            (1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):
        x = inp

        x = self.norm1(x)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x_avg, x_max = x.chunk(2, dim=1)
        x_avg = self.sca_avg(x_avg)*x_avg
        x_max = self.sca_max(x_max)*x_max
        x = torch.cat([x_avg, x_max], dim=1)
        x = self.conv3(x)

        x = self.dropout1(x)

        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)

        x = self.dropout2(x)

        return y + x * self.gamma

class NAFBlock(EmbedBlock):
    def __init__(self, c, DW_Expand=2, FFN_Expand=2, drop_out_rate=0.):
        super().__init__()
        dw_channel = c * DW_Expand
        self.conv1 = nn.Conv2d(in_channels=c, out_channels=dw_channel,
                               kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv2 = nn.Conv2d(in_channels=dw_channel, out_channels=dw_channel, kernel_size=3, padding=1, stride=1, groups=dw_channel,
                               bias=True)
        self.conv3 = nn.Conv2d(in_channels=dw_channel // 2, out_channels=c,
                               kernel_size=1, padding=0, stride=1, groups=1, bias=True)

        # Simplified Channel Attention
        # self.sca = nn.Sequential(
        #     nn.AdaptiveAvgPool2d(1),
        #     nn.Conv2d(in_channels=dw_channel // 2, out_channels=dw_channel // 2, kernel_size=1, padding=0, stride=1,
        #               groups=1, bias=True),
        # )
        self.sca_avg = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels=dw_channel // 4, out_channels=dw_channel // 4, kernel_size=1, padding=0, stride=1,
                      groups=1, bias=True),
        )
        self.sca_max = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            nn.Conv2d(in_channels=dw_channel // 4, out_channels=dw_channel // 4, kernel_size=1, padding=0, stride=1,
                      groups=1, bias=True),
        )

        # SimpleGate
        self.sg = SimpleGate()

        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(in_channels=c, out_channels=ffn_channel,
                               kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv5 = nn.Conv2d(in_channels=ffn_channel // 2, out_channels=c,
                               kernel_size=1, padding=0, stride=1, groups=1, bias=True)

        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)

        self.dropout1 = nn.Dropout(
            drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.dropout2 = nn.Dropout(
            drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros(
            (1, c, 1, 1)), requires_grad=True)
        self.time_emb = nn.Sequential(
            nn.SiLU(),
            nn.Linear(256, c),
        )

    def forward(self, inp, t):
        x = inp

        x = self.norm1(x)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x_avg, x_max = x.chunk(2, dim=1)
        x_avg = self.sca_avg(x_avg)*x_avg
        x_max = self.sca_max(x_max)*x_max
        x = torch.cat([x_avg, x_max], dim=1)
        x = self.conv3(x)

        x = self.dropout1(x)

        y = inp + x * self.beta

        y = y+self.time_emb(t)[..., None, None]

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)

        x = self.dropout2(x)

        return y + x * self.gamma


class SARCrossAttn(nn.Module):
    """SAR fusion by channel cross-attention (DB-CR style).

    Queries come from the denoiser features x (already holding Fc), keys and values
    from the SAR features fs. The attention map is channel x channel (c x c), so the
    cost does not grow with image size. `scale` starts at zero: at initialization
    this block returns x unchanged, i.e. the network is exactly DiffCR.
    `avail` (b,) is 1 for samples with at least one SAR image and 0 otherwise:
    samples without SAR skip the fusion and get exactly the DiffCR features.
    """
    def __init__(self, c, heads=1):
        super().__init__()
        assert c % heads == 0
        self.h = heads
        self.norm_x = LayerNorm2d(c)
        self.norm_s = LayerNorm2d(c)
        self.q = nn.Conv2d(c, c, 1)
        self.kv = nn.Conv2d(c, 2 * c, 1)
        self.proj = nn.Conv2d(c, c, 1)
        self.temp = nn.Parameter(torch.ones(heads, 1, 1))
        self.scale = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x, fs, avail=None):
        b, c, h, w = x.shape
        q = self.q(self.norm_x(x)).reshape(b, self.h, c // self.h, h * w)
        k, v = self.kv(self.norm_s(fs)).reshape(b, 2, self.h, c // self.h, h * w).unbind(1)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1) * self.temp).softmax(dim=-1)   # (b, heads, c/h, c/h)
        out = self.scale * self.proj((attn @ v).reshape(b, c, h, w))
        if avail is not None:
            out = out * avail.view(b, 1, 1, 1)
        return x + out


class SARInject(nn.Module):
    """Early fusion: a 3x3 conv from the SAR channels to the condition features, added
    to cond_intro's output for the same date. Weights start at exactly zero and there is
    no bias, so (1) at initialization the network is exactly the pretrained DiffCR, and
    (2) a missing SAR image (all zeros) always adds exactly zero.
    Not named "...Conv" on purpose: the repo's init_weights() re-initializes every module
    whose class name contains "Conv", which would undo the zero initialization.
    """
    def __init__(self, c_in, c_out):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(c_out, c_in, 3, 3))

    def forward(self, s):
        return F.conv2d(s, self.weight, padding=1)


class UNet(nn.Module):
    """DiffCR denoiser + Sentinel-1, two ways of adding the SAR (set by `fusion`):

      fusion="crossattn"  separate SAR encoder; at every encoder stage the SAR features Fs are
                          fused into the denoiser by channel cross-attention (zero-init scale).
      fusion="early"      no extra encoder; each SAR date is added to the condition encoder's input
                          features of the same date through a zero-init 3x3 conv (SARInject).
      fusion="none"       plain DiffCR (SAR channels must not be in the input).

    Input channels, in this order (Network.forward builds [y_cond | y_t]):
        [ cloudy S2 x n_opt_dates (3 each) | S1 x n_sar_dates (2 each) | noisy y_t (3) ]
    S1 slot i is the SAR image paired with S2 date i (all zeros when there is none).
    All parameters that belong to SAR have "sar" in their name (used for their own learning rate).
    """

    def __init__(
        self,
        img_channel=3,
        width=64,
        middle_blk_num=1,
        enc_blk_nums=[1, 1, 1, 1],
        dec_blk_nums=[1, 1, 1, 1],
        n_opt_dates=3,
        sar_channel=2,
        n_sar_dates=1,
        sar_heads=[1, 1, 2, 4],
        fusion="crossattn",
    ):
        super().__init__()
        assert fusion in ("crossattn", "early", "none"), fusion
        if fusion == "early":
            assert n_sar_dates == n_opt_dates, "early fusion pairs each SAR date with one S2 date"
        self.fusion = fusion
        self.img_channel = img_channel
        self.n_opt_dates = n_opt_dates
        self.sar_channel = sar_channel if fusion != "none" else 0
        self.n_sar_dates = n_sar_dates if fusion != "none" else 0

        self.intro = nn.Conv2d(img_channel, width, 3, padding=1, bias=True)
        self.cond_intro = nn.Conv2d(img_channel, width, 3, padding=1, bias=True)
        self.ending = nn.Conv2d(width, img_channel, 3, padding=1, bias=True)
        if fusion == "early":
            self.cond_intro_sar = SARInject(sar_channel, width)
        if fusion == "crossattn":
            self.sar_intro = nn.Conv2d(sar_channel, width, 3, padding=1, bias=True)

        self.encoders = nn.ModuleList()
        self.cond_encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.cond_downs = nn.ModuleList()
        if fusion == "crossattn":
            self.sar_encoders = nn.ModuleList()
            self.sar_fusions = nn.ModuleList()
            self.sar_downs = nn.ModuleList()

        chan = width
        for num, heads in zip(enc_blk_nums, sar_heads):
            self.encoders.append(EmbedSequential(*[NAFBlock(chan) for _ in range(num)]))
            self.cond_encoders.append(nn.Sequential(*[CondNAFBlock(chan) for _ in range(num)]))
            self.downs.append(nn.Conv2d(chan, 2 * chan, 2, 2))
            self.cond_downs.append(nn.Conv2d(chan, 2 * chan, 2, 2))
            if fusion == "crossattn":
                self.sar_encoders.append(nn.Sequential(*[CondNAFBlock(chan) for _ in range(num)]))
                self.sar_fusions.append(SARCrossAttn(chan, heads=heads))
                self.sar_downs.append(nn.Conv2d(chan, 2 * chan, 2, 2))
            chan = chan * 2

        self.middle_blks = EmbedSequential(*[NAFBlock(chan) for _ in range(middle_blk_num)])

        for num in dec_blk_nums:
            self.ups.append(nn.Sequential(nn.Conv2d(chan, chan * 2, 1, bias=False), nn.PixelShuffle(2)))
            chan = chan // 2
            self.decoders.append(EmbedSequential(*[NAFBlock(chan) for _ in range(num)]))

        self.padder_size = 2 ** len(self.encoders)
        self.emb = partial(gamma_embedding, dim=64)
        self.map = nn.Sequential(
            nn.Linear(64, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
        )

    def forward(self, inp, gammas):
        t = self.map(self.emb(gammas.view(-1, )))
        inp = self.check_image_size(inp)

        c_img, n_opt = self.img_channel, self.n_opt_dates
        c_sar, n_sar = self.sar_channel, self.n_sar_dates
        n_cond = c_img * n_opt
        n_s1 = c_sar * n_sar
        expected = n_cond + n_s1 + c_img
        if inp.shape[1] != expected:
            raise ValueError(
                f"UNet (fusion={self.fusion}) got {inp.shape[1]} input channels but expects {expected} "
                f"({n_opt} optical dates x {c_img} + {n_sar} SAR dates x {c_sar} + {c_img} noisy). "
                f"Check use_sar in the dataset and n_opt_dates / n_sar_dates / fusion in the config."
            )

        b, _, h, w = inp.shape
        cond = inp[:, :n_cond].reshape(b * n_opt, c_img, h, w)    # S2 dates -> batch, shared weights
        x = inp[:, n_cond + n_s1:]                                 # noisy y_t

        x = self.intro(x)
        cond = self.cond_intro(cond)

        if self.fusion != "none":
            sar = inp[:, n_cond:n_cond + n_s1].reshape(b * n_sar, c_sar, h, w)
            # a SAR slot counts as present if it is not all zeros (the dataset fills missing slots with 0)
            date_ok = (sar.flatten(1).abs().amax(1) > 0).float().view(b, n_sar)     # (b, n_sar)
            sample_ok = (date_ok.sum(1) > 0).float()                                 # (b,)

        if self.fusion == "early":
            cond = cond + self.cond_intro_sar(sar)        # date i of S2 + date i of S1 (zero if missing)
        elif self.fusion == "crossattn":
            sar = self.sar_intro(sar)

        encs = []
        for i, (encoder, down, cond_encoder, cond_down) in enumerate(
                zip(self.encoders, self.downs, self.cond_encoders, self.cond_downs)):
            x = encoder(x, t)
            cond = cond_encoder(cond)
            bc, c, hh, ww = cond.shape
            fc = cond.view(b, n_opt, c, hh, ww).sum(dim=1)              # Fc: sum over S2 dates
            x = x + fc

            if self.fusion == "crossattn":
                sar = self.sar_encoders[i](sar)
                feats = sar.view(b, n_sar, c, hh, ww) * date_ok.view(b, n_sar, 1, 1, 1)
                fs = feats.sum(dim=1)                                    # Fs: sum over PRESENT S1 dates
                x = self.sar_fusions[i](x, fs, sample_ok)                # no SAR at all -> unchanged
                sar = self.sar_downs[i](sar)

            encs.append(x)
            x = down(x)
            cond = cond_down(cond)

        x = self.middle_blks(x, t)

        for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
            x = up(x)
            x = x + enc_skip
            x = decoder(x, t)

        x = self.ending(x)
        return x

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h))
        return x
