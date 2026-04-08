import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# NextViT Backbone Components

class MHCA(nn.Module):
    """Multi-Head Convolutional Attention module"""
    def __init__(self, dim, num_heads=8, bias=False):
        super(MHCA, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, padding=1, 
                                    groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        # 移除錯誤的行: features = self.backbone(x)
        
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        
        q = q.reshape(b, self.num_heads, c // self.num_heads, h * w)
        k = k.reshape(b, self.num_heads, c // self.num_heads, h * w)
        v = v.reshape(b, self.num_heads, c // self.num_heads, h * w)
        
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = F.softmax(attn, dim=-1)
        
        out = (attn @ v)
        out = out.reshape(b, c, h, w)
        
        out = self.project_out(out)
        return out


class NCB(nn.Module):
    """Next Convolution Block"""
    def __init__(self, dim, mlp_ratio=4.0, dropout=0.):
        super(NCB, self).__init__()
        self.norm = nn.BatchNorm2d(dim)
        self.mhca = MHCA(dim)
        
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, mlp_hidden_dim, kernel_size=1),
            nn.BatchNorm2d(mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(mlp_hidden_dim, dim, kernel_size=1),
            nn.BatchNorm2d(dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        identity = x
        x = self.norm(x)
        x = self.mhca(x) + identity
        x = self.mlp(x) + x
        return x


class E_MHSA(nn.Module):
    """Efficient Multi-Head Self-Attention"""
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super(E_MHSA, self).__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class NTB(nn.Module):
    """Next Transformer Block"""
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.):
        super(NTB, self).__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.e_mhsa = E_MHSA(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.mhca = MHCA(dim, num_heads=num_heads)
        
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(drop)
        )

    def forward(self, x):
        # Converting from CNN format (B, C, H, W) to Transformer format (B, N, C)
        B, C, H, W = x.shape
        x_flat = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        
        # E-MHSA
        identity = x_flat
        x_sa = self.norm1(x_flat)
        x_sa = self.e_mhsa(x_sa)
        x_sa = x_sa + identity
        
        # Reshape back to CNN format for MHCA
        x_cnn = x_sa.transpose(1, 2).reshape(B, C, H, W)
        
        # MHCA
        x_ca = self.mhca(x_cnn) + x_cnn
        
        # Back to transformer format
        x_ca_flat = x_ca.flatten(2).transpose(1, 2)
        
        # MLP
        x_flat = self.mlp(self.norm2(x_ca_flat)) + x_ca_flat
        
        # Reshape back to CNN format
        x = x_flat.transpose(1, 2).reshape(B, C, H, W)
        
        return x


class PatchEmbedding(nn.Module):
    """Patch Embedding layer"""
    def __init__(self, in_channels, out_channels, stride=1):
        super(PatchEmbedding, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.GELU()

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.activation(x)
        return x


class NextViTStage(nn.Module):
    """NextViT stage with NCB and NTB blocks"""
    def __init__(self, in_channels, out_channels, num_blocks, stride=1, 
                 ncb_ratio=0.5, num_heads=8, mlp_ratio=4.0):
        super(NextViTStage, self).__init__()
        
        self.patch_embedding = PatchEmbedding(in_channels, out_channels, stride)
        
        blocks = []
        num_ncb = int(num_blocks * ncb_ratio)
        
        for i in range(num_blocks):
            if i < num_ncb:
                blocks.append(NCB(out_channels, mlp_ratio))
            else:
                blocks.append(NTB(out_channels, num_heads, mlp_ratio))
        
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        x = self.patch_embedding(x)
        x = self.blocks(x)
        return x


class NextViTBackbone(nn.Module):
    """NextViT Backbone for YOLO-HV"""
    def __init__(self, in_channels=3):
        super(NextViTBackbone, self).__init__()
        
        # Initial convolution
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        
        # Build stages
        self.stage1 = NextViTStage(32, 64, num_blocks=2, stride=2, num_heads=1)
        self.stage2 = NextViTStage(64, 128, num_blocks=2, stride=2, num_heads=2)
        self.stage3 = NextViTStage(128, 256, num_blocks=4, stride=2, num_heads=4)
        self.stage4 = NextViTStage(256, 512, num_blocks=2, stride=2, num_heads=8)
        
        # Final processing
        self.norm = nn.BatchNorm2d(512)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, 1000)  # 1000 for ImageNet compatibility
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        # Store outputs for feature pyramid
        outputs = []
        
        x = self.conv1(x)
        outputs.append(x)  # 1/2
        
        x = self.stage1(x)
        outputs.append(x)  # 1/4
        
        x = self.stage2(x)
        outputs.append(x)  # 1/8
        
        x = self.stage3(x)
        outputs.append(x)  # 1/16
        
        x = self.stage4(x)
        outputs.append(x)  # 1/32
        
        return outputs


# Neck Network Components

# 修改後的 MSDConv 類，解決通道數不匹配問題
class MSDConv(nn.Module):
    """Multi-Scale Convolution with Dilated Convolution Module"""
    def __init__(self, in_channels, out_channels):
        super(MSDConv, self).__init__()
        
        # 確保輸出通道數可以被 4 整除
        self.out_channels = out_channels
        quarter_channels = out_channels // 4
        
        # 初始卷積以減少維度
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)
        
        # 多尺度路徑
        self.conv_1x1 = nn.Conv2d(out_channels, quarter_channels, kernel_size=1, stride=1)
        self.conv_3x3 = nn.Conv2d(out_channels, quarter_channels, kernel_size=3, stride=1, padding=1)
        self.dconv_3x3 = nn.Conv2d(out_channels, quarter_channels, kernel_size=3, stride=1, 
                                   padding=3, dilation=3, groups=quarter_channels)
        
        # 添加一個額外的卷積以獲得正確的通道數
        # 這將確保我們總是有與 out_channels 相同的通道數
        self.extra_conv = nn.Conv2d(3 * quarter_channels, out_channels, kernel_size=1)
        
        # EMA 注意力
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.conv1(x)
        
        # 分割為不同路徑
        x1 = self.conv_1x1(x)
        x2 = self.conv_3x3(x)
        x3 = self.dconv_3x3(x)
        
        # 連接結果
        out = torch.cat([x1, x2, x3], dim=1)
        
        # 使用額外的卷積確保通道數匹配
        out = self.extra_conv(out)
        
        # 應用注意力
        attention = self.attention(out)
        out = out * attention
        
        return out


class Res2Block(nn.Module):
    """Res2Block module for multi-scale feature extraction"""
    def __init__(self, in_channels, out_channels, stride=1, scale=4):
        super(Res2Block, self).__init__()
        self.scale = scale
        width = out_channels // scale
        self.width = width
        
        # Initial 1x1 convolution
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1)
        
        # 3x3 convolutions at different scales
        self.convs = nn.ModuleList()
        for i in range(scale-1):
            self.convs.append(nn.Conv2d(width, width, kernel_size=3, stride=stride, padding=1))
        
        # Ensure correct dimension for residual connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
            )

    def forward(self, x):
        out = self.conv1(x)
        
        # Split the channels
        spx = torch.split(out, self.width, 1)
        
        # Process each scale separately
        outputs = [spx[0]]
        for i in range(1, self.scale):
            if i < len(self.convs) + 1:
                sp = spx[i] if i == 1 else spx[i] + outputs[-1]
                if i < len(self.convs):
                    outputs.append(self.convs[i-1](sp))
                else:
                    outputs.append(sp)
        
        # Concatenate results
        out = torch.cat(outputs, 1)
        
        # Add residual connection
        out = out + self.shortcut(x)
        
        return out


# 修正後的 C3_Res2Block 類，添加了調試打印
class C3_Res2Block(nn.Module):
    """C3 Module with Res2Block inside"""
    def __init__(self, in_channels, out_channels, n=1, bottleneck=True):
        super(C3_Res2Block, self).__init__()
        c_ = out_channels // 2 if bottleneck else out_channels
        
        # 確保輸入通道數匹配
        self.cv1 = nn.Conv2d(in_channels, c_, kernel_size=1, stride=1)
        self.cv2 = nn.Conv2d(in_channels, c_, kernel_size=1, stride=1)
        
        # Res2Block 模塊
        self.res2blocks = nn.Sequential(*[Res2Block(c_, c_) for _ in range(n)])
        
        # 輸出卷積
        self.cv3 = nn.Conv2d(2 * c_, out_channels, kernel_size=1, stride=1)

    def forward(self, x):
        # 打印來調試
        # print(f"C3_Res2Block input shape: {x.shape}")
        
        # 分支 1
        x1 = self.cv1(x)
        # print(f"After cv1 shape: {x1.shape}")
        x1 = self.res2blocks(x1)
        # print(f"After res2blocks shape: {x1.shape}")
        
        # 分支 2
        x2 = self.cv2(x)
        # print(f"After cv2 shape: {x2.shape}")
        
        # 連接兩個分支
        cat_result = torch.cat((x1, x2), dim=1)
        # print(f"After concat shape: {cat_result.shape}")
        
        # 最終卷積
        result = self.cv3(cat_result)
        # print(f"C3_Res2Block output shape: {result.shape}")
        
        return result


class CARAFE(nn.Module):
    """Content-Aware ReAssembly of FEatures for upsampling"""
    def __init__(self, channels, scale_factor=2, up_kernel=5, up_group=1, encoder_kernel=3, encoder_dilation=1):
        super(CARAFE, self).__init__()
        self.scale_factor = scale_factor
        self.up_kernel = up_kernel
        self.up_group = up_group
        
        self.kernel_encoder = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=encoder_kernel, 
                      padding=encoder_dilation*(encoder_kernel-1)//2, 
                      dilation=encoder_dilation),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, up_kernel * up_kernel * up_group, kernel_size=1),
        )
        
        self.unfold = nn.Unfold(kernel_size=up_kernel, padding=up_kernel//2)

    def forward(self, x):
        b, c, h, w = x.size()
        
        # Generate kernel weights
        kernel_weights = self.kernel_encoder(x)
        
        # Resize feature map
        x = F.interpolate(x, scale_factor=self.scale_factor, mode='nearest')
        b, c, h2, w2 = x.size()
        
        # Unfold and reshape for kernel weighting
        kernel_weights = kernel_weights.view(b, self.up_group, self.up_kernel * self.up_kernel, h, w)
        kernel_weights = F.interpolate(kernel_weights.flatten(1, 2), scale_factor=self.scale_factor, mode='nearest')
        kernel_weights = kernel_weights.view(b, self.up_group, self.up_kernel * self.up_kernel, h2, w2)
        kernel_weights = kernel_weights.softmax(dim=2)
        
        # Group the channels for calculation
        g_x = x.view(b, self.up_group, c // self.up_group, h2, w2)
        
        # Unfold and apply weights
        unfolded_x = self.unfold(g_x.view(b * self.up_group, c // self.up_group, h2, w2))
        unfolded_x = unfolded_x.view(b, self.up_group, c // self.up_group, self.up_kernel * self.up_kernel, h2 * w2)
        
        weighted_x = (kernel_weights.view(b, self.up_group, self.up_kernel * self.up_kernel, h2 * w2).unsqueeze(2) * 
                      unfolded_x).sum(dim=3)
        weighted_x = weighted_x.view(b, c, h2, w2)
        
        return weighted_x


# DyHead Detection Head Components

class DyHead(nn.Module):
    """Dynamic Head with task, spatial, and scale attention"""
    def __init__(self, in_channels, num_classes=80, anchors=3):
        super(DyHead, self).__init__()
        self.num_classes = num_classes
        self.anchors = anchors
        
        # Task-aware, Spatial-aware, and Scale-aware attention layers
        self.task_attn = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels),
            nn.Sigmoid()
        )
        
        self.scale_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Output layers
        self.cls_conv = nn.Conv2d(in_channels, num_classes * anchors, kernel_size=3, padding=1)
        self.reg_conv = nn.Conv2d(in_channels, 4 * anchors, kernel_size=3, padding=1)
        self.obj_conv = nn.Conv2d(in_channels, 1 * anchors, kernel_size=3, padding=1)

    def forward(self, x):
        # Apply attention mechanisms
        task_attention = self.task_attn(x)
        spatial_attention = self.spatial_attn(x)
        scale_attention = self.scale_attn(x)
        
        # Combine attentions
        x = x * task_attention * spatial_attention * scale_attention
        
        # Prediction heads
        cls_output = self.cls_conv(x)
        reg_output = self.reg_conv(x)
        obj_output = self.obj_conv(x)
        
        return cls_output, reg_output, obj_output


# Main YOLO-HyperVision Model

class YOLO_HV(nn.Module):
    """YOLO-HyperVision: A Vision Transformer backbone-based enhancement of YOLOv5"""
    def __init__(self, num_classes=80, backbone_pretrained=False):
        super(YOLO_HV, self).__init__()
        
        # Backbone: NextViT
        self.backbone = NextViTBackbone()
        
        # Neck Network
        self.c3_res2block1 = C3_Res2Block(512, 256)
        self.carafe1 = CARAFE(256)
        self.conv_cat1 = nn.Conv2d(512, 256, kernel_size=1)
        
        # 修改 c3_res2block2 的輸入通道數，從原來的 256 改為 128
        # 因為 msdconv1 輸出是 128 通道而不是 256 通道
        self.c3_res2block2 = C3_Res2Block(128, 128)
        self.carafe2 = CARAFE(128)
        self.conv_cat2 = nn.Conv2d(256, 128, kernel_size=1)
        
        self.c3_res2block3 = C3_Res2Block(128, 128)
        self.conv_cat3 = nn.Conv2d(128, 128, kernel_size=1)
        
        self.msdconv1 = MSDConv(256, 128)
        self.msdconv2 = MSDConv(128, 128)
        
        # Detection Heads (one for each scale)
        self.detect1 = DyHead(128, num_classes=num_classes)  # For smallest objects (1/8)
        self.detect2 = DyHead(128, num_classes=num_classes)  # For medium objects (1/16)
        self.detect3 = DyHead(256, num_classes=num_classes)  # For large objects (1/32)

    def forward(self, x):
        # Backbone
        features = self.backbone(x)
        
        # Neck
        x32 = features[4]  # 1/32 scale feature
        x16 = features[3]  # 1/16 scale feature
        x8 = features[2]   # 1/8 scale feature
        
        # FPN top-down path
        p5 = self.c3_res2block1(x32)
        
        p5_up = self.carafe1(p5)
        
        # Ensure p5_up has the same spatial size as x16
        if p5_up.shape[2:] != x16.shape[2:]:
            p5_up = F.interpolate(p5_up, size=x16.shape[2:], mode='bilinear', align_corners=False)
        
        p4 = self.conv_cat1(torch.cat([p5_up, x16], dim=1))
        
        p4 = self.msdconv1(p4)
        
        p4 = self.c3_res2block2(p4)
        
        p4_up = self.carafe2(p4)
        
        # Ensure p4_up has the same spatial size as x8
        if p4_up.shape[2:] != x8.shape[2:]:
            p4_up = F.interpolate(p4_up, size=x8.shape[2:], mode='bilinear', align_corners=False)
        
        p3 = self.conv_cat2(torch.cat([p4_up, x8], dim=1))
        
        p3 = self.msdconv2(p3)
        
        p3 = self.c3_res2block3(p3)
        
        # Detection heads
        out1 = self.detect1(p3)  # 1/8 scale
        out2 = self.detect2(p4)  # 1/16 scale
        out3 = self.detect3(p5)  # 1/32 scale
        
        return [out1, out2, out3]


# Example usage
if __name__ == "__main__":
    # Create a sample input tensor
    batch_size = 1
    channels = 3
    height = 640
    width = 640
    x = torch.randn(batch_size, channels, height, width)
    
    # Initialize model
    model = YOLO_HV(num_classes=10)  # For 10 classes (like in VisDrone)
    
    # Run inference
    outputs = model(x)
    
    # Print output shapes
    for i, output in enumerate(outputs):
        cls_output, reg_output, obj_output = output
        print(f"Scale {i+1}:")
        print(f"  Classification output shape: {cls_output.shape}")
        print(f"  Regression output shape: {reg_output.shape}")
        print(f"  Objectness output shape: {obj_output.shape}")