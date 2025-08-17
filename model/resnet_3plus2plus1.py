import torch
import torch.nn as nn
import torch.nn.functional as F
from .r2plus1d import SpatioTemporalConv, SpatioTemporalResLayer, SpatioTemporalResBlock

# created according to the network details: https://ailb-web.ing.unimore.it/icpr/media/posters/11375.pdf and https://www.eee.hku.hk/optima/pub/conference/2101_ICPRa.pdf
# Basic block adopted from https://github.com/kenshohara/3D-ResNets-PyTorch/blob/master/models/resnet.py

def conv3x3x3(in_planes, out_planes, stride=1):
    return nn.Conv3d(in_planes,
                     out_planes,
                     kernel_size=3,
                     stride=stride,
                     padding=1,
                     bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()

        self.conv1 = conv3x3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3x3(planes, planes)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

class ResNet3DBlock(nn.Module):
    def __init__(self, in_channels, out_channels, **kwargs):
        super().__init__()
        downsampling = nn.Sequential(
            nn.Conv3d(
                in_channels,
                out_channels,
                kernel_size=1,
                **kwargs
            ),
            nn.BatchNorm3d(out_channels)
            ) if in_channels != out_channels else None
        self.resnet_block = BasicBlock(in_channels, out_channels, downsample=downsampling)
    
    def forward(self, x):
        return self.resnet_block(x)

class Resnet3plus2plus1(nn.Module):
    def __init__(self, layer_sizes, normalize_outputs=True):
        super().__init__()
        self.stem3d = SpatioTemporalConv(3, 64, [3, 7, 7], stride=[1, 2, 2], padding=[1, 3, 3])
        # R(2+1) blocks 
        self.res2plus1_block1 = SpatioTemporalResLayer(64, 64, 3, layer_sizes[0], block_type=SpatioTemporalResBlock)
        # 3D ResNet blocks
        self.resnet3d_block1 = ResNet3DBlock(64, 128)
        self.resnet3d_block2 = ResNet3DBlock(128, 256)
        self.resnet3d_block3 = ResNet3DBlock(256, 512)
        # 
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.linear = nn.Linear(512, 128)
        self.normalize_outputs = normalize_outputs

    def forward(self, x):
        x = self.stem3d(x)
        x = self.res2plus1_block1(x)

        x = self.resnet3d_block1(x)
        x = self.resnet3d_block2(x)
        x = self.resnet3d_block3(x)

        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.linear(x)

        if self.normalize_outputs:
            x = F.normalize(x, p=2, dim=1)
        return x

if __name__ == "__main__":
    model = Resnet3plus2plus1(layer_sizes=[2,2])
    test_data = torch.randn(1, 3, 64, 224, 224)
    with torch.no_grad():
        outputs = model(test_data)
    
    print("Resnet(3+2+1)D model output size ::", outputs.shape)
    print("Number of parameters ::", sum(p.numel() for p in model.parameters()))