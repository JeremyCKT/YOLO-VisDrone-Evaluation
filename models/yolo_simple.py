import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNSiLU(nn.Module):
    """Standard convolution with BatchNorm and SiLU activation"""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """Standard bottleneck block"""
    def __init__(self, in_channels, out_channels, shortcut=True, expansion=0.5):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.cv1 = ConvBNSiLU(in_channels, hidden_channels, 1, 1)
        self.cv2 = ConvBNSiLU(hidden_channels, out_channels, 3, 1, 1)
        self.use = shortcut and in_channels == out_channels

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.use else self.cv2(self.cv1(x))


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions"""
    def __init__(self, in_channels, out_channels, n=1, shortcut=True, expansion=0.5):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.cv1 = ConvBNSiLU(in_channels, hidden_channels, 1, 1)
        self.cv2 = ConvBNSiLU(in_channels, hidden_channels, 1, 1)
        self.cv3 = ConvBNSiLU(2 * hidden_channels, out_channels, 1)
        self.m = nn.Sequential(*[Bottleneck(hidden_channels, hidden_channels, shortcut, expansion) for _ in range(n)])

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer"""
    def __init__(self, in_channels, out_channels, k=5):
        super().__init__()
        c_ = in_channels // 2
        self.cv1 = ConvBNSiLU(in_channels, c_, 1, 1)
        self.cv2 = ConvBNSiLU(c_ * 4, out_channels, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        x = self.cv1(x)
        with torch.no_grad():
            y1 = self.m(x)
            y2 = self.m(y1)
            return self.cv2(torch.cat([x, y1, y2, self.m(y2)], 1))


class Detect(nn.Module):
    """Detection head"""
    def __init__(self, nc=80, anchors=(), ch=()):
        super().__init__()
        self.nc = nc  # number of classes
        self.no = nc + 5  # number of outputs per anchor
        self.nl = len(anchors)  # number of detection layers
        self.na = len(anchors[0]) // 2  # number of anchors
        self.grid = [torch.zeros(1)] * self.nl
        self.anchor_grid = [torch.zeros(1)] * self.nl
        self.register_buffer('anchors', torch.tensor(anchors).float().view(self.nl, -1, 2))
        self.m = nn.ModuleList(nn.Conv2d(x, self.no * self.na, 1) for x in ch)
        self.stride = torch.tensor([8, 16, 32])

    def forward(self, x):
        z = []
        for i in range(self.nl):
            x[i] = self.m[i](x[i])
            bs, _, ny, nx = x[i].shape
            x[i] = x[i].view(bs, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2).contiguous()
            
            if not self.training:
                if self.grid[i].shape[2:4] != x[i].shape[2:4]:
                    self.grid[i], self.anchor_grid[i] = self._make_grid(nx, ny, i)
                
                y = x[i].sigmoid()
                y[..., 0:2] = (y[..., 0:2] * 2. - 0.5 + self.grid[i]) * self.stride[i]
                y[..., 2:4] = (y[..., 2:4] * 2) ** 2 * self.anchor_grid[i]
                z.append(y.view(bs, -1, self.no))
        
        return x if self.training else (torch.cat(z, 1),) if self.export else (torch.cat(z, 1), x)

    def _make_grid(self, nx=20, ny=20, i=0):
        d = self.anchors[i].device
        if check_version(torch.__version__, '1.10.0'):
            yv, xv = torch.meshgrid([torch.arange(ny, device=d), torch.arange(nx, device=d)], indexing='ij')
        else:
            yv, xv = torch.meshgrid([torch.arange(ny, device=d), torch.arange(nx, device=d)])
        grid = torch.stack((xv, yv), 2).expand((1, self.na, ny, nx, 2)).float()
        anchor_grid = (self.anchors[i].clone() * self.stride[i]).view((1, self.na, 1, 1, 2)).expand((1, self.na, ny, nx, 2)).float()
        return grid, anchor_grid


def check_version(current='0.0.0', minimum='0.0.0', name='version ', pinned=False, hard=False, verbose=False):
    """Check version vs. required version"""
    # Simple version comparison for torch
    current_parts = [int(x) for x in current.split('.')]
    minimum_parts = [int(x) for x in minimum.split('.')]
    
    for i in range(max(len(current_parts), len(minimum_parts))):
        curr = current_parts[i] if i < len(current_parts) else 0
        min_val = minimum_parts[i] if i < len(minimum_parts) else 0
        if curr > min_val:
            return True
        elif curr < min_val:
            return False
    return True  # Equal versions


class YOLOSimple(nn.Module):
    """Simplified YOLO model with proven architecture"""
    def __init__(self, num_classes=80, anchors=None):
        super().__init__()
        self.num_classes = num_classes
        
        # Default anchors for COCO
        if anchors is None:
            self.anchors = [
                [10, 13, 16, 30, 33, 23],  # P3/8
                [30, 61, 62, 45, 59, 119],  # P4/16
                [116, 90, 156, 198, 373, 326]  # P5/32
            ]
        else:
            self.anchors = anchors
        
        # Backbone
        self.backbone = nn.Sequential(
            ConvBNSiLU(3, 32, 3, 2, 1),  # 0-P1/2
            ConvBNSiLU(32, 64, 3, 2, 1),  # 1-P2/4
            C3(64, 64, 1),
            ConvBNSiLU(64, 128, 3, 2, 1),  # 3-P3/8
            C3(128, 128, 2),
            ConvBNSiLU(128, 256, 3, 2, 1),  # 5-P4/16
            C3(256, 256, 3),
            ConvBNSiLU(256, 512, 3, 2, 1),  # 7-P5/32
            C3(512, 512, 1),
            SPPF(512, 512, 5),  # 9
        )
        
        # Neck - Fixed channel dimensions
        self.neck = nn.ModuleList([
            ConvBNSiLU(512, 256, 1, 1),  # 10: 512 -> 256
            nn.Upsample(None, 2, 'nearest'),  # 11: Upsample
            C3(512, 256, 1, False),  # 12: 512 (256+256) -> 256
            ConvBNSiLU(256, 128, 1, 1),  # 13: 256 -> 128
            nn.Upsample(None, 2, 'nearest'),  # 14: Upsample
            C3(256, 128, 1, False),  # 15: 256 (128+128) -> 128
            ConvBNSiLU(128, 128, 3, 2),  # 16: 128 -> 128, downsample
            C3(384, 256, 1, False),  # 17: 384 (128+256) -> 256
            ConvBNSiLU(256, 256, 3, 2),  # 18: 256 -> 256, downsample
            C3(512, 512, 1, False),  # 19: 512 (256+256) -> 512
        ])
        
        # Detection heads
        self.detect = Detect(num_classes, self.anchors, [128, 256, 512])
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x):
        # Backbone
        features = []
        for i, layer in enumerate(self.backbone):
            x = layer(x)
            if i in [4, 6, 9]:  # P3, P4, P5
                features.append(x)
        
        # Neck with skip connections
        p5 = self.neck[0](features[-1])  # 512 -> 256
        p5_up = self.neck[1](p5)  # Upsample
        if p5_up.shape[2:] != features[-2].shape[2:]:
            p5_up = F.interpolate(p5_up, size=features[-2].shape[2:], mode='nearest')
        p4 = torch.cat([p5_up, features[-2]], 1)  # 256 + 256 = 512
        p4 = self.neck[2](p4)  # 512 -> 256
        p4_up = self.neck[3](p4)  # 256 -> 128
        p4_up = self.neck[4](p4_up)  # Upsample
        if p4_up.shape[2:] != features[-3].shape[2:]:
            p4_up = F.interpolate(p4_up, size=features[-3].shape[2:], mode='nearest')
        p3 = torch.cat([p4_up, features[-3]], 1)  # 128 + 128 = 256
        p3 = self.neck[5](p3)  # 256 -> 128 (P3/8)
        p4_down = self.neck[6](p3)
        if p4_down.shape[2:] != p4.shape[2:]:
            p4_down = F.interpolate(p4_down, size=p4.shape[2:], mode='nearest')
        p4 = torch.cat([p4_down, p4], 1)  # 128 + 256 = 384
        p4 = self.neck[7](p4)  # 384 -> 256 (P4/16)
        p5_down = self.neck[8](p4)
        if p5_down.shape[2:] != p5.shape[2:]:
            p5_down = F.interpolate(p5_down, size=p5.shape[2:], mode='nearest')
        p5 = torch.cat([p5_down, p5], 1)  # 256 + 256 = 512
        p5 = self.neck[9](p5)  # 512 -> 512 (P5/32)
        
        # Detection heads
        return self.detect([p3, p4, p5])


# Alias for compatibility
YOLO_HV = YOLOSimple 