import torch
import torch.nn as nn
import torch.nn.functional as F

from .variables import _MODEL_STAGE_DEPTH, _TEMPORAL_KERNEL_BASIS, _POOL1
from .utils import VideoModelStem, FuseFastToSlow, AdaptiveHead
from .resnet_helper import ResStage


def preprocess_data(input_video, alpha=4):
    # Expects input video frames (batch_size, n_channels, n_frames, width, height)
    n_frames = input_video.size(2)
    m = n_frames % alpha
    fast_pathway = input_video[:, :, : (n_frames - m), :, :]
    slow_pathway = fast_pathway[:, :, ::alpha, :, :]
    return slow_pathway, fast_pathway


class SlowFast(nn.Module):
    """
    SlowFast model builder for SlowFast network.

    Christoph Feichtenhofer, Haoqi Fan, Jitendra Malik, and Kaiming He.
    "SlowFast networks for video recognition."
    https://arxiv.org/pdf/1812.03982.pdf
    """

    def __init__(self, cfg):
        """
        The `__init__` method of any subclass should also contain these
            arguments.
        Args:
            cfg (CfgNode): model building configs, details are in the
                comments of the config file.
        """
        super(SlowFast, self).__init__()
        self.norm_module = nn.BatchNorm3d
        self.cfg = cfg
        self.num_pathways = 2
        self._construct_network(cfg)

    def _construct_network(self, cfg):
        """
        Builds a SlowFast model. The first pathway is the Slow pathway and the
            second pathway is the Fast pathway.
        Args:
            cfg (CfgNode): model building configs, details are in the
                comments of the config file.
        """
        assert cfg.MODEL.ARCH in _POOL1.keys()
        pool_size = _POOL1[cfg.MODEL.ARCH]
        assert len({len(pool_size), self.num_pathways}) == 1
        assert cfg.RESNET.DEPTH in _MODEL_STAGE_DEPTH.keys()

        (d2, d3, d4, d5) = _MODEL_STAGE_DEPTH[cfg.RESNET.DEPTH]

        num_groups = cfg.RESNET.NUM_GROUPS
        width_per_group = cfg.RESNET.WIDTH_PER_GROUP
        dim_inner = num_groups * width_per_group
        out_dim_ratio = cfg.SLOWFAST.BETA_INV // cfg.SLOWFAST.FUSION_CONV_CHANNEL_RATIO

        temp_kernel = _TEMPORAL_KERNEL_BASIS[cfg.MODEL.ARCH]

        self.s1 = VideoModelStem(
            dim_in=cfg.DATA.INPUT_CHANNEL_NUM,
            dim_out=[width_per_group, width_per_group // cfg.SLOWFAST.BETA_INV],
            kernel=[temp_kernel[0][0] + [7, 7], temp_kernel[0][1] + [7, 7]],
            stride=[[1, 2, 2]] * 2,
            padding=[
                [temp_kernel[0][0][0] // 2, 3, 3],
                [temp_kernel[0][1][0] // 2, 3, 3],
            ],
            norm_module=self.norm_module,
        )
        self.s1_fuse = FuseFastToSlow(
            width_per_group // cfg.SLOWFAST.BETA_INV,
            cfg.SLOWFAST.FUSION_CONV_CHANNEL_RATIO,
            cfg.SLOWFAST.FUSION_KERNEL_SZ,
            cfg.SLOWFAST.ALPHA,
            norm_module=self.norm_module,
        )

        self.s2 = ResStage(
            dim_in=[
                width_per_group + width_per_group // out_dim_ratio,
                width_per_group // cfg.SLOWFAST.BETA_INV,
            ],
            dim_out=[
                width_per_group * 4,
                width_per_group * 4 // cfg.SLOWFAST.BETA_INV,
            ],
            dim_inner=[dim_inner, dim_inner // cfg.SLOWFAST.BETA_INV],
            temp_kernel_sizes=temp_kernel[1],
            stride=cfg.RESNET.SPATIAL_STRIDES[0],
            num_blocks=[d2] * 2,
            num_groups=[num_groups] * 2,
            num_block_temp_kernel=cfg.RESNET.NUM_BLOCK_TEMP_KERNEL[0],
            nonlocal_inds=cfg.NONLOCAL.LOCATION[0],
            nonlocal_group=cfg.NONLOCAL.GROUP[0],
            nonlocal_pool=cfg.NONLOCAL.POOL[0],
            instantiation=cfg.NONLOCAL.INSTANTIATION,
            trans_func_name=cfg.RESNET.TRANS_FUNC,
            dilation=cfg.RESNET.SPATIAL_DILATIONS[0],
            norm_module=self.norm_module,
        )
        self.s2_fuse = FuseFastToSlow(
            width_per_group * 4 // cfg.SLOWFAST.BETA_INV,
            cfg.SLOWFAST.FUSION_CONV_CHANNEL_RATIO,
            cfg.SLOWFAST.FUSION_KERNEL_SZ,
            cfg.SLOWFAST.ALPHA,
            norm_module=self.norm_module,
        )

        for pathway in range(self.num_pathways):
            pool = nn.MaxPool3d(
                kernel_size=pool_size[pathway],
                stride=pool_size[pathway],
                padding=[0, 0, 0],
            )
            self.add_module("pathway{}_pool".format(pathway), pool)

        self.s3 = ResStage(
            dim_in=[
                width_per_group * 4 + width_per_group * 4 // out_dim_ratio,
                width_per_group * 4 // cfg.SLOWFAST.BETA_INV,
            ],
            dim_out=[
                width_per_group * 8,
                width_per_group * 8 // cfg.SLOWFAST.BETA_INV,
            ],
            dim_inner=[dim_inner * 2, dim_inner * 2 // cfg.SLOWFAST.BETA_INV],
            temp_kernel_sizes=temp_kernel[2],
            stride=cfg.RESNET.SPATIAL_STRIDES[1],
            num_blocks=[d3] * 2,
            num_groups=[num_groups] * 2,
            num_block_temp_kernel=cfg.RESNET.NUM_BLOCK_TEMP_KERNEL[1],
            nonlocal_inds=cfg.NONLOCAL.LOCATION[1],
            nonlocal_group=cfg.NONLOCAL.GROUP[1],
            nonlocal_pool=cfg.NONLOCAL.POOL[1],
            instantiation=cfg.NONLOCAL.INSTANTIATION,
            trans_func_name=cfg.RESNET.TRANS_FUNC,
            dilation=cfg.RESNET.SPATIAL_DILATIONS[1],
            norm_module=self.norm_module,
        )
        # self.s3_fuse = FuseFastToSlow(
        #     width_per_group * 8 // cfg.SLOWFAST.BETA_INV,
        #     cfg.SLOWFAST.FUSION_CONV_CHANNEL_RATIO,
        #     cfg.SLOWFAST.FUSION_KERNEL_SZ,
        #     cfg.SLOWFAST.ALPHA,
        #     norm_module=self.norm_module,
        # )

        # self.s4 = ResStage(
        #     dim_in=[
        #         width_per_group * 8 + width_per_group * 8 // out_dim_ratio,
        #         width_per_group * 8 // cfg.SLOWFAST.BETA_INV,
        #     ],
        #     dim_out=[
        #         width_per_group * 16,
        #         width_per_group * 16 // cfg.SLOWFAST.BETA_INV,
        #     ],
        #     dim_inner=[dim_inner * 4, dim_inner * 4 // cfg.SLOWFAST.BETA_INV],
        #     temp_kernel_sizes=temp_kernel[3],
        #     stride=cfg.RESNET.SPATIAL_STRIDES[2],
        #     num_blocks=[d4] * 2,
        #     num_groups=[num_groups] * 2,
        #     num_block_temp_kernel=cfg.RESNET.NUM_BLOCK_TEMP_KERNEL[2],
        #     nonlocal_inds=cfg.NONLOCAL.LOCATION[2],
        #     nonlocal_group=cfg.NONLOCAL.GROUP[2],
        #     nonlocal_pool=cfg.NONLOCAL.POOL[2],
        #     instantiation=cfg.NONLOCAL.INSTANTIATION,
        #     trans_func_name=cfg.RESNET.TRANS_FUNC,
        #     dilation=cfg.RESNET.SPATIAL_DILATIONS[2],
        #     norm_module=self.norm_module,
        # )
        # self.s4_fuse = FuseFastToSlow(
        #     width_per_group * 16 // cfg.SLOWFAST.BETA_INV,
        #     cfg.SLOWFAST.FUSION_CONV_CHANNEL_RATIO,
        #     cfg.SLOWFAST.FUSION_KERNEL_SZ,
        #     cfg.SLOWFAST.ALPHA,
        #     norm_module=self.norm_module,
        # )

        # self.s5 = ResStage(
        #     dim_in=[
        #         width_per_group * 16 + width_per_group * 16 // out_dim_ratio,
        #         width_per_group * 16 // cfg.SLOWFAST.BETA_INV,
        #     ],
        #     dim_out=[
        #         width_per_group * 32,
        #         width_per_group * 32 // cfg.SLOWFAST.BETA_INV,
        #     ],
        #     dim_inner=[dim_inner * 8, dim_inner * 8 // cfg.SLOWFAST.BETA_INV],
        #     temp_kernel_sizes=temp_kernel[4],
        #     stride=cfg.RESNET.SPATIAL_STRIDES[3],
        #     num_blocks=[d5] * 2,
        #     num_groups=[num_groups] * 2,
        #     num_block_temp_kernel=cfg.RESNET.NUM_BLOCK_TEMP_KERNEL[3],
        #     nonlocal_inds=cfg.NONLOCAL.LOCATION[3],
        #     nonlocal_group=cfg.NONLOCAL.GROUP[3],
        #     nonlocal_pool=cfg.NONLOCAL.POOL[3],
        #     instantiation=cfg.NONLOCAL.INSTANTIATION,
        #     trans_func_name=cfg.RESNET.TRANS_FUNC,
        #     dilation=cfg.RESNET.SPATIAL_DILATIONS[3],
        #     norm_module=self.norm_module,
        # )
        self.head = AdaptiveHead(
            cfg.MODEL.NUM_AVERAGE_FEATURES_CONCAT, cfg.MODEL.NUM_CLASSES
        )

    def forward(self, x):
        x = preprocess_data(
            x, self.cfg.SLOWFAST.ALPHA
        )  # returns [slow_pathway, fast_pathway]
        x = self.s1(x)
        x = self.s1_fuse(x)
        x = self.s2(x)
        x = self.s2_fuse(x)
        for pathway in range(self.num_pathways):
            pool = getattr(self, "pathway{}_pool".format(pathway))
            x[pathway] = pool(x[pathway])
        x = self.s3(x)
        # x = self.s3_fuse(x)
        # x = self.s4(x)
        # x = self.s4_fuse(x)
        # x = self.s5(x)
        x = self.head(x)
        if self.cfg.MODEL.NORMALIZE_OUTPUT:
            x = F.normalize(x, p=2, dim=1)
        return x
