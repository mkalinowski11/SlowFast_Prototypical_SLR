import torch
import torch.nn as nn
import torch.nn.functional as F


class SlowFastEmbedding(nn.Module):
    """
    A Slow-Fast network that outputs an embedding for video input, designed for
    prototypical neural networks in sign language recognition.

    Args:
        embedding_dim (int): Dimension of the output embedding (e.g., 128).
        alpha (int): Temporal sampling ratio between fast and slow pathways (e.g., 8).
        beta (float): Channel reduction factor for the fast pathway (e.g., 1/8).
    """

    def __init__(self, embedding_dim=128, alpha=8, beta=1 / 8):
        super(SlowFastEmbedding, self).__init__()

        # Hyperparameters
        self.alpha = alpha
        self.beta = beta

        # Channel configurations for slow and fast pathways
        slow_channels = [64, 128, 256, 512]  # Channels at each stage for slow pathway
        fast_channels = [
            int(c * beta) for c in slow_channels
        ]  # Reduced channels for fast pathway

        # Number of stages (e.g., 4 stages like in ResNet)
        num_stages = len(slow_channels)

        # Define initial layers for both pathways
        self.slow_initial = nn.Sequential(
            nn.Conv3d(
                3,
                slow_channels[0],
                kernel_size=(1, 7, 7),
                stride=(1, 2, 2),
                padding=(0, 3, 3),
            ),
            nn.BatchNorm3d(slow_channels[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )

        self.fast_initial = nn.Sequential(
            nn.Conv3d(
                3,
                fast_channels[0],
                kernel_size=(5, 7, 7),
                stride=(1, 2, 2),
                padding=(2, 3, 3),
            ),
            nn.BatchNorm3d(fast_channels[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )

        # Define slow and fast pathways as lists of blocks
        self.slow_path = nn.ModuleList()
        self.fast_path = nn.ModuleList()
        self.lateral_connections = nn.ModuleList()

        for i in range(num_stages):
            in_slow = slow_channels[i - 1] if i > 0 else slow_channels[0]
            in_fast = fast_channels[i - 1] if i > 0 else fast_channels[0]
            out_slow = slow_channels[i]
            out_fast = fast_channels[i]

            # Slow pathway block (3D conv + BN + ReLU)
            stride = (2, 2, 2) if i > 0 else (1, 1, 1)
            self.slow_path.append(
                nn.Sequential(
                    nn.Conv3d(
                        in_slow,
                        out_slow,
                        kernel_size=(3, 3, 3),
                        stride=stride,
                        padding=(1, 1, 1),
                    ),
                    nn.BatchNorm3d(out_slow),
                    nn.ReLU(inplace=True),
                )
            )

            # Fast pathway block
            self.fast_path.append(
                nn.Sequential(
                    nn.Conv3d(
                        in_fast,
                        out_fast,
                        kernel_size=(3, 3, 3),
                        stride=stride,
                        padding=(1, 1, 1),
                    ),
                    nn.BatchNorm3d(out_fast),
                    nn.ReLU(inplace=True),
                )
            )

            # Lateral connection from fast to slow
            self.lateral_connections.append(
                nn.Conv3d(
                    in_channels=fast_channels[i],
                    out_channels=slow_channels[i],
                    kernel_size=(5, 1, 1),
                    stride=(alpha, 1, 1),
                    padding=(2, 0, 0),
                )
            )

        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

        # Embedding layer
        feat_dim = (
            slow_channels[-1] + fast_channels[-1]
        )  # Concatenated feature dimension
        self.fc = nn.Linear(feat_dim, embedding_dim)
        self.normalize = True

    def forward(self, x):
        """
        Forward pass of the SlowFastEmbedding network.

        Args:
            x (torch.Tensor): Input video tensor of shape [N, 3, T_f, H, W], where
                              T_f is the number of frames for the fast pathway.

        Returns:
            torch.Tensor: Embedding of shape [N, embedding_dim].
        """
        # Input shape: [N, 3, T_f, H, W]
        T_f = x.size(2)
        T_s = T_f // self.alpha  # Number of frames for slow pathway

        # Sample frames for slow pathway
        indices = torch.linspace(0, T_f - 1, T_s).long().to(x.device)
        x_slow = x[:, :, indices, :, :]
        x_fast = x

        # Initial processing
        slow_feature = self.slow_initial(x_slow)
        fast_feature = self.fast_initial(x_fast)

        for i in range(len(self.slow_path)):
            # Apply fast pathway block
            fast_feature = self.fast_path[i](fast_feature)

            lateral = self.lateral_connections[i](fast_feature)
            # slow_feature = slow_feature + lateral

            # Apply slow pathway block
            slow_feature = self.slow_path[i](slow_feature)
            # Lateral connection: transform fast feature to match slow feature
            slow_feature = slow_feature + lateral

        # Global average pooling
        pooled_slow = self.global_pool(slow_feature).view(
            x.size(0), -1
        )  # [N, slow_channels[-1]]
        pooled_fast = self.global_pool(fast_feature).view(
            x.size(0), -1
        )  # [N, fast_channels[-1]]

        # Concatenate features from both pathways
        features = torch.cat([pooled_slow, pooled_fast], dim=1)  # [N, feat_dim]

        # Compute embedding
        embedding = self.fc(features)  # [N, embedding_dim]

        if self.normalize:
            embedding = F.normalize(embedding, p=2, dim=1)

        return embedding


# SlowFast Test
if __name__ == "__main__":
    embed_dim = 128
    alpha = 8
    beta = 1 / alpha
    model = SlowFastEmbedding(embedding_dim=embed_dim, alpha=alpha, beta=beta)
    # [b_size, ch, frames, height, width]
    example_input = torch.randn(1, 3, 64, 224, 224)
    embed = model(example_input)
    print(embed.shape)
    assert tuple(embed.shape) == (1, embed_dim), "Expected output mismatch"
