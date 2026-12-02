"""BEN3 architecture adapted from ComfyUI-BEN3, cfce04a; see licenses/BEN3.txt."""
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
except ImportError as exc:
    raise ImportError("ALRemover BEN3 requires Transformers 4.56 or later with DINOv3.") from exc

ENCODER_NAME = "facebook/dinov3-vitb16-pretrain-lvd1689m"


def normalize_state_dict_keys(
    state_dict: Dict[str, torch.Tensor],
    target_keys,
) -> Dict[str, torch.Tensor]:
    """Align DINOv3 encoder layer key prefixes across transformers 4.56.x and 5.x."""
    target_set = set(target_keys)
    has_model_prefix = any(k.startswith("encoder.model.layer.") for k in target_set)
    ckpt_has_model_prefix = any(k.startswith("encoder.model.layer.") for k in state_dict)
    ckpt_has_plain_prefix = any(k.startswith("encoder.layer.") for k in state_dict)

    if has_model_prefix and ckpt_has_plain_prefix and not ckpt_has_model_prefix:
        return {
            (k.replace("encoder.layer.", "encoder.model.layer.", 1) if k.startswith("encoder.layer.") else k): v
            for k, v in state_dict.items()
        }
    if not has_model_prefix and ckpt_has_model_prefix and not ckpt_has_plain_prefix:
        return {
            (k.replace("encoder.model.layer.", "encoder.layer.", 1) if k.startswith("encoder.model.layer.") else k): v
            for k, v in state_dict.items()
        }
    return state_dict


class BaseDPTSegmentation(nn.Module):
    def __init__(
        self,
        num_classes: int = 1,
        num_outputs: int = 3,
        encoder_name: str = ENCODER_NAME,
        features: int = 256,
        out_channels: Optional[List[int]] = None,
        use_bn: bool = True,
        use_clstoken: bool = False,
    ):
        super().__init__()
        self.patch_size = 16
        self.encoder_name = encoder_name
        if encoder_name != ENCODER_NAME:
            raise ValueError(f"This BEN3 checkpoint is built for {ENCODER_NAME}.")

        encoder_config = DINOv3ViTConfig(
            patch_size=16,
            hidden_size=768,
            intermediate_size=3072,
            num_hidden_layers=12,
            num_attention_heads=12,
            hidden_act="gelu",
            attention_dropout=0.0,
            initializer_range=0.02,
            layer_norm_eps=1e-5,
            rope_theta=100.0,
            image_size=224,
            num_channels=3,
            query_bias=True,
            key_bias=False,
            value_bias=True,
            proj_bias=True,
            mlp_bias=True,
            layerscale_value=1.0,
            drop_path_rate=0.0,
            use_gated_mlp=False,
            num_register_tokens=4,
            pos_embed_shift=None,
            pos_embed_jitter=None,
            pos_embed_rescale=2.0,
        )
        self.encoder = DINOv3ViTModel(encoder_config)
        self.intermediate_layer_idx = {ENCODER_NAME: [2, 5, 8, 11]}
        dim = self.encoder.config.hidden_size
        self.n_register_tokens = getattr(self.encoder.config, "num_register_tokens", 4)
        out_channels = out_channels or [256, 512, 1024, 1024]
        self.seg_head = self._create_segmentation_head(
            nclass=num_classes,
            num_outputs=num_outputs,
            in_channels=dim,
            features=features,
            use_bn=use_bn,
            out_channels=out_channels,
            use_clstoken=use_clstoken,
            patch_size=self.patch_size,
        )

    def _create_segmentation_head(self, **kwargs):
        raise NotImplementedError

    def extract_intermediate_features(self, x: torch.Tensor):
        layer_indices = self.intermediate_layer_idx.get(self.encoder_name, [2, 5, 8, 11])
        outputs = self.encoder(pixel_values=x, output_hidden_states=True, return_dict=True)
        hidden_states = outputs.hidden_states
        features = []
        for layer_idx in layer_indices:
            hidden_state = hidden_states[layer_idx]
            if self.seg_head.use_clstoken:
                cls_token = hidden_state[:, 0]
                patch_tokens = hidden_state[:, 1 + self.n_register_tokens :]
                features.append((patch_tokens, cls_token))
            else:
                patch_tokens = hidden_state[:, 1 + self.n_register_tokens :]
                features.append((patch_tokens,))
        return features


class DPTSegmentation(BaseDPTSegmentation):
    def _create_segmentation_head(self, **kwargs):
        return DPTSegmentationHead(**kwargs)

    def forward(self, x: torch.Tensor):
        h, w = x.shape[-2:]
        features = self.extract_intermediate_features(x)
        patch_h, patch_w = (h // 16, w // 16)
        return self.seg_head(features, patch_h, patch_w)


class BaseDPTSegmentationHead(nn.Module):
    def __init__(
        self,
        nclass: int,
        in_channels: int,
        num_outputs: int = 3,
        features: int = 256,
        use_bn: bool = False,
        out_channels: Optional[List[int]] = None,
        use_clstoken: bool = False,
        patch_size: int = 16,
    ):
        super().__init__()
        if out_channels is None:
            out_channels = [256, 512, 1024, 1024]
        self.nclass = nclass
        self.patch_size = patch_size
        self.use_clstoken = use_clstoken
        self._init_projections(in_channels, out_channels)
        self._init_resize_layers(out_channels)
        self._init_readout_projections(in_channels, use_clstoken)
        self._init_dpt_components(out_channels, features, use_bn)
        self._init_output_heads(features, num_outputs)

    def _init_projections(self, in_channels: int, out_channels: List[int]):
        self.projects = nn.ModuleList(
            [nn.Conv2d(in_channels, out_channel, kernel_size=1, stride=1, padding=0) for out_channel in out_channels]
        )

    def _init_resize_layers(self, out_channels: List[int]):
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(out_channels[0], out_channels[0], kernel_size=4, stride=4, padding=0),
                nn.ConvTranspose2d(out_channels[1], out_channels[1], kernel_size=2, stride=2, padding=0),
                nn.Identity(),
                nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1),
            ]
        )

    def _init_readout_projections(self, in_channels: int, use_clstoken: bool):
        if use_clstoken:
            self.readout_projects = nn.ModuleList(
                [nn.Sequential(nn.Linear(2 * in_channels, in_channels), nn.GELU()) for _ in range(4)]
            )
        else:
            self.readout_projects = None

    def _init_dpt_components(self, out_channels: List[int], features: int, use_bn: bool):
        self.scratch = _make_scratch(out_channels, features, groups=1, expand=False)
        self.scratch.refinenet1 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet2 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet3 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet4 = _make_fusion_block(features, use_bn)

    def _init_output_heads(self, features: int, num_outputs: int):
        self.mask_head = MultiMaskHead(features, num_outputs, inter_features=32)
        self.classifier_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(features, 64),
            nn.ReLU(True),
            nn.Linear(64, num_outputs),
        )

    def process_encoder_features(self, out_features, patch_h: int, patch_w: int):
        processed_features = []
        for i, feature_tuple in enumerate(out_features):
            if self.use_clstoken:
                patch_tokens, cls_token = (feature_tuple[0], feature_tuple[1])
                readout = cls_token.unsqueeze(1).expand_as(patch_tokens)
                x = self.readout_projects[i](torch.cat((patch_tokens, readout), -1))
            else:
                x = feature_tuple[0]
            x = x.permute(0, 2, 1).reshape(x.shape[0], x.shape[-1], patch_h, patch_w)
            x = self.projects[i](x)
            x = self.resize_layers[i](x)
            processed_features.append(x)
        return processed_features


class DPTSegmentationHead(BaseDPTSegmentationHead):
    def forward(self, out_features, patch_h: int, patch_w: int):
        processed_features = self.process_encoder_features(out_features, patch_h, patch_w)
        layer_1_rn = self.scratch.layer1_rn(processed_features[0])
        layer_2_rn = self.scratch.layer2_rn(processed_features[1])
        layer_3_rn = self.scratch.layer3_rn(processed_features[2])
        layer_4_rn = self.scratch.layer4_rn(processed_features[3])
        path_4 = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        path_3 = self.scratch.refinenet3(path_4, layer_3_rn, size=layer_2_rn.shape[2:])
        path_2 = self.scratch.refinenet2(path_3, layer_2_rn, size=layer_1_rn.shape[2:])
        path_1 = self.scratch.refinenet1(path_2, layer_1_rn)
        aux_out = self.classifier_head(path_1)
        pred_masks = self.mask_head(path_1, (int(patch_h * self.patch_size), int(patch_w * self.patch_size)))
        return (pred_masks, aux_out)


def _make_scratch(in_shape: List[int], out_shape: int, groups: int = 1, expand: bool = False):
    scratch = nn.Module()
    out_shape1 = out_shape
    out_shape2 = out_shape
    out_shape3 = out_shape
    out_shape4 = out_shape if len(in_shape) >= 4 else None
    if expand:
        out_shape1 = out_shape
        out_shape2 = out_shape * 2
        out_shape3 = out_shape * 4
        out_shape4 = out_shape * 8 if len(in_shape) >= 4 else None
    scratch.layer1_rn = nn.Conv2d(in_shape[0], out_shape1, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer2_rn = nn.Conv2d(in_shape[1], out_shape2, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer3_rn = nn.Conv2d(in_shape[2], out_shape3, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    if len(in_shape) >= 4:
        scratch.layer4_rn = nn.Conv2d(in_shape[3], out_shape4, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    return scratch


class ResidualConvUnit(nn.Module):
    def __init__(self, features: int, activation: nn.Module, bn: bool):
        super().__init__()
        self.bn = bn
        self.groups = 1
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=self.groups)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=self.groups)
        if self.bn:
            self.bn1 = nn.BatchNorm2d(features)
            self.bn2 = nn.BatchNorm2d(features)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.activation(x)
        out = self.conv1(out)
        if self.bn:
            out = self.bn1(out)
        out = self.activation(out)
        out = self.conv2(out)
        if self.bn:
            out = self.bn2(out)
        return out + x


class FeatureFusionBlock(nn.Module):
    def __init__(
        self,
        features: int,
        activation: nn.Module,
        deconv: bool = False,
        bn: bool = False,
        expand: bool = False,
        align_corners: bool = False,
        size=None,
    ):
        super().__init__()
        self.deconv = deconv
        self.align_corners = align_corners
        self.groups = 1
        self.expand = expand
        self.size = size
        out_features = features // 2 if expand else features
        self.out_conv = nn.Conv2d(features, out_features, kernel_size=1, stride=1, padding=0, bias=True, groups=1)
        self.resConfUnit1 = ResidualConvUnit(features, activation, bn)
        self.resConfUnit2 = ResidualConvUnit(features, activation, bn)

    def forward(self, *xs: torch.Tensor, size=None) -> torch.Tensor:
        output = xs[0]
        if len(xs) == 2:
            res = self.resConfUnit1(xs[1])
            output = output + res
        output = self.resConfUnit2(output)
        if size is not None:
            modifier = {"size": size}
        elif self.size is not None:
            modifier = {"size": self.size}
        else:
            modifier = {"scale_factor": 2}
        output = F.interpolate(output, **modifier, mode="bilinear", align_corners=self.align_corners)
        return self.out_conv(output)


def _make_fusion_block(features: int, use_bn: bool, size=None) -> FeatureFusionBlock:
    return FeatureFusionBlock(
        features,
        nn.ReLU(False),
        deconv=False,
        bn=use_bn,
        expand=False,
        align_corners=False,
        size=size,
    )


class MultiMaskHead(nn.Module):
    def __init__(self, in_features: int, n_masks: int, inter_features: int = 32):
        super().__init__()
        self.output_conv1 = nn.Conv2d(in_features, in_features // 2, kernel_size=3, stride=1, padding=1)
        self.upsample_2x = nn.Sequential(
            nn.ConvTranspose2d(in_features // 2, inter_features * 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_features * 2, inter_features * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.mask_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(inter_features * 2, inter_features, kernel_size=3, stride=1, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(inter_features, 1, kernel_size=1, stride=1, padding=0),
                )
                for _ in range(n_masks)
            ]
        )

    def forward(self, x: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
        feat = self.output_conv1(x)
        feat = self.upsample_2x(feat)
        feat = F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False, antialias=False)
        masks = [head(feat) for head in self.mask_heads]
        return torch.cat(masks, dim=1)
