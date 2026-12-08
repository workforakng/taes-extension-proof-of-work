"""SEW-ResNet spiking classifier: inference only.

This is the student network used for the spiking rows of Table II: a residual
network of leaky integrate-and-fire neurons, trained directly by surrogate
gradient at T = 4 timesteps.

The model rebuilds itself from the architecture stored inside its checkpoint,
so the code and the weights cannot drift apart. Nothing here trains.

Only the forward path is needed at inference. The backward of `_ATan` is kept
so this file is the same network that was trained, but its forward is exactly
the Heaviside step, which is what produces the spikes.
"""

import math

import torch
import torch.nn as nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _ATan(torch.autograd.Function):
    """Spike: 1 if the membrane potential crossed threshold, else 0."""

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        grad = ctx.alpha / 2.0 / (1.0 + (math.pi / 2.0 * ctx.alpha * x).pow(2))
        return grad_output * grad, None


class LIFNode(nn.Module):
    """Leaky integrate-and-fire neuron with a hard reset to zero."""

    def __init__(self, kind, tau, v_threshold, alpha, detach_reset):
        super().__init__()
        self.kind, self.tau, self.v_threshold = kind, tau, v_threshold
        self.alpha, self.detach_reset = alpha, detach_reset
        self.v = None

    def reset(self):
        """Clear the membrane potential. Every new image starts from rest."""
        self.v = None

    def forward(self, x):
        if self.v is None:
            self.v = torch.zeros_like(x)
        if self.kind == 'lif':
            v = self.v + (x - self.v) / self.tau
        else:
            v = self.v + x
        spike = _ATan.apply(v - self.v_threshold, self.alpha)
        s = spike.detach() if self.detach_reset else spike
        self.v = v * (1.0 - s)
        return spike


class SpikeSeq(nn.Module):
    """Steps one layer of neurons through T timesteps of a [T*N, ...] tensor."""

    def __init__(self, cfg):
        super().__init__()
        self.T = int(cfg['timesteps'])
        self.node = LIFNode(cfg['neuron'], float(cfg['lif_tau']), float(cfg['v_threshold']),
                            float(cfg['surrogate_alpha']), bool(cfg['detach_reset']))

    def forward(self, x):
        xs = x.reshape(self.T, x.shape[0] // self.T, *x.shape[1:])
        return torch.stack([self.node(xs[t]) for t in range(self.T)], dim=0).flatten(0, 1)

    def forward_static(self, x):
        """Same input current at every timestep. Used by the analog stem."""
        return torch.stack([self.node(x) for _ in range(self.T)], dim=0).flatten(0, 1)


class SEWBlock(nn.Module):
    """Pre-activation residual block; the shortcut is added to the spikes."""

    def __init__(self, cin, cout, stride, cfg):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.sn1 = SpikeSeq(cfg)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.sn2 = SpikeSeq(cfg)
        self.shortcut = None
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, 0, bias=False),
                                          nn.BatchNorm2d(cout), SpikeSeq(cfg))

    def forward(self, x):
        out = self.sn1(self.bn1(self.conv1(x)))
        out = self.sn2(self.bn2(self.conv2(out)))
        identity = x if self.shortcut is None else self.shortcut(x)
        return out + identity


class SpikingResNet(nn.Module):
    """Input [N, C, H, W] in [0, 1]. Output: class scores averaged over T timesteps."""

    def __init__(self, cfg, num_classes):
        super().__init__()
        self.T = int(cfg['timesteps'])
        self.in_size = cfg['student_img_size']
        cin = 1 if cfg['grayscale'] else 3
        mean, std = ((0.5,), (0.5,)) if cin == 1 else (IMAGENET_MEAN, IMAGENET_STD)
        self.register_buffer('mean', torch.tensor(mean).view(1, cin, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(std).view(1, cin, 1, 1), persistent=False)

        widths, stem = list(cfg['student_widths']), cfg['student_stem']
        self.stem_conv = nn.Conv2d(cin, widths[0], stem['kernel'], stem['stride'], stem['kernel'] // 2, bias=False)
        self.stem_bn = nn.BatchNorm2d(widths[0])
        self.stem_sn = SpikeSeq(cfg)
        self.stem_pool = nn.MaxPool2d(3, 2, 1) if stem['pool'] else nn.Identity()

        blocks, c = [], widths[0]
        for stage, (width, depth) in enumerate(zip(widths, cfg['student_blocks'])):
            for b in range(depth):
                blocks.append(SEWBlock(c, width, 2 if (b == 0 and stage > 0) else 1, cfg))
                c = width
        self.layers = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c, num_classes)

    def reset(self):
        for m in self.modules():
            if isinstance(m, SpikeSeq):
                m.node.reset()

    def forward(self, x):
        self.reset()
        if self.in_size and x.shape[-1] != self.in_size:
            x = torch.nn.functional.interpolate(x, size=(self.in_size, self.in_size),
                                                mode='bilinear', align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        n = x.shape[0]
        current = self.stem_bn(self.stem_conv(x))       # analog encoder, once per image
        s = self.stem_sn.forward_static(current)        # [T*N, C, H, W] spikes
        s = self.stem_pool(s)
        s = self.layers(s)
        s = self.pool(s).flatten(1)
        return self.fc(s).view(self.T, n, -1).mean(dim=0)


def load(path, device='cpu'):
    """Rebuild the network from its checkpoint and return it, ready to run.

    The checkpoint carries the architecture it was trained with, so the same two
    files always describe the same network.
    """
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = dict(ck['config'])
    cfg['neuron'] = cfg.get('neuron', 'lif')            # plain PyTorch neuron, no extra package needed
    num_classes = ck['model']['fc.weight'].shape[0]
    model = SpikingResNet(cfg, num_classes)
    model.load_state_dict(ck['model'])
    return model.to(device).eval(), cfg


def load_image(path, load_size=224):
    """Read one photo the way the network was trained to see it.

    Squashed to a square so the aspect ratio is dropped, in [0, 1]. The network
    then scales it to its own input size.
    """
    import numpy as np
    from PIL import Image
    im = Image.open(path).convert('RGB').resize((load_size, load_size), Image.BILINEAR)
    arr = np.asarray(im, dtype='float32') / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)
