"""Change Detection Model segmentation model."""

import logging
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from geo_deep_learning.models.change_detection.cbam import CBAM
from geo_deep_learning.models.change_detection.channel_dropout import ChannelDropout
from geo_deep_learning.models.change_detection.difference_feature_attention import (
    DifferenceFeatureAttention,
)
from geo_deep_learning.models.change_detection.metadata_film_conditioner import (
    MetadataFiLMConditioner,
)
from geo_deep_learning.models.change_detection.signed_difference import (
    SignedDifferenceChannel,
)
from geo_deep_learning.models.change_detection.sub_models.changestar2 import (
    ChangeStar2Base,
    ChangeStar2Large,
    ChangeStar2Small,
)
from geo_deep_learning.models.segmentation.base import BaseSegmentationModel

from .sub_models.changeformer.original_change_former import (
    ChangeFormerV5,
    ChangeFormerV6,
    ChangeFormerV7,
)

logger = logging.getLogger(__name__)

# All currently supported backbones share the same default construction kwargs.
_DEFAULT_BACKBONE_KWARGS: dict[str, Any] = {"decoder_softmax": False, "embed_dim": 256}

# Maps a user-facing model key (the ``change_detection_model`` argument) to the
# backbone class that implements it. Kept as a single module-level constant
# (instead of being rebuilt on every ``__init__`` call) so the registry is
# created once and the mapping is easy to audit/extend in one place.
_MODEL_REGISTRY: dict[str, Callable[..., torch.nn.Module]] = {
    "changeformer": ChangeFormerV6,
    "changeformer_5": ChangeFormerV5,
    "changeformer_6": ChangeFormerV6,
    "changeformer_7": ChangeFormerV7,
    "changestar2": ChangeStar2Base,
    "changestar2_small": ChangeStar2Small,
    "changestar2_base": ChangeStar2Base,
    "changestar2_large": ChangeStar2Large,
}


class ChangeDetectionModel(BaseSegmentationModel):
    """
    Change Detection segmentation model.

    When ``use_metadata_film=True``, SAT_PASS and BEAM are no longer fed as
    constant spatial bands.  Instead a lightweight FiLM layer modulates the
    input channels *before* the Transformer encoder, letting the network learn
    acquisition-specific adjustments without wasting encoder capacity.
    """

    def __init__(
        self,
        change_detection_model: str = "changeformer",
        in_channels: int = 3,
        out_channels: int = 2,
        use_metadata_film: bool = False,
        film_embed_dim: int = 32,
        film_metadata_fields: dict[str, int] | None = None,
        use_cbam: bool = False,
        cbam_reduction: int = 4,
        use_channel_dropout: bool = False,
        channel_dropout_prob: float = 0.1,
        use_dfa: bool = False,
        dfa_gate_hidden: int = 16,
        use_signed_difference: bool = False,
        signed_difference_channels: int | None = None,
        signed_difference_normalize: bool = False,
        **kwargs,
    ) -> None:
        """
        Initialize Change Detection segmentation model.

        Args:
            change_detection_model: Model variant key (see ``_MODEL_REGISTRY``, e.g.
                'changeformer_7' or 'changestar2').
            in_channels: Number of *data-only* input channels (excluding metadata
                bands).
            out_channels: Number of output classes.
            use_metadata_film: If True, create a FiLM conditioner for metadata.
            film_embed_dim: Embedding dimension for the FiLM conditioner.
            film_metadata_fields: Dict mapping field name to num categories.
                Example: {"sat_pass": 2, "beam": 4, "season": 4}
                If None, defaults to {"sat_pass": 2, "beam": 4}.
            use_cbam: If True, apply CBAM (Channel & Spatial Attention) after FiLM.
                Helps the model focus on relevant bands and spatial regions.
            cbam_reduction: Channel attention reduction ratio for CBAM.
            use_channel_dropout: If True, randomly drop input channels during training.
                Improves robustness to noisy/missing SAR bands.
            channel_dropout_prob: Probability of dropping each channel.
            use_dfa: If True, apply Difference Feature Attention on decoder outputs.
                Learns to gate unreliable intermediate decoder predictions.
            dfa_gate_hidden: Hidden dim for DFA gating MLP.
            use_signed_difference: If True, append the signed temporal difference
                (x1 - x2) as extra input channels before the encoder. Injects the
                *direction* of change (e.g. a drop of SAR backscatter = burned).
            signed_difference_channels: If given, a learnable 1x1 conv
                compresses the signed difference to this many channels. If None,
                the full signed difference (in_channels) is appended.
            signed_difference_normalize: If True, bound the signed-difference
                channels to [-1, 1] via tanh.

        """
        super().__init__()

        # Signed difference channel (built first so we know the encoder's input size)
        self.signed_difference: SignedDifferenceChannel | None = None
        encoder_in_channels = in_channels
        if use_signed_difference:
            self.signed_difference = SignedDifferenceChannel(
                in_channels=in_channels,
                project_channels=signed_difference_channels,
                normalize=signed_difference_normalize,
            )
            encoder_in_channels = in_channels + self.signed_difference.extra_channels

        self.change_detection_model = self._build_backbone(
            change_detection_model,
            encoder_in_channels,
            out_channels,
            **kwargs,
        )
        logger.info(
            "Using change_detection_model=%s (in_channels=%d, "
            "encoder_in_channels=%d, out_channels=%d)",
            change_detection_model,
            in_channels,
            encoder_in_channels,
            out_channels,
        )

        # FiLM conditioner for acquisition metadata
        self.use_metadata_film = use_metadata_film
        self.film_conditioner: MetadataFiLMConditioner | None = None
        if use_metadata_film:
            self.film_conditioner = MetadataFiLMConditioner(
                in_channels=in_channels,
                embed_dim=film_embed_dim,
                metadata_fields=film_metadata_fields,
            )

        # CBAM: Channel & Spatial Attention (after FiLM, before encoder)
        self.cbam: CBAM | None = None
        if use_cbam:
            self.cbam = CBAM(
                in_channels=in_channels,
                reduction=cbam_reduction,
                residual=True,
            )

        # Stochastic Channel Dropout (training-only regularization)
        self.channel_dropout: ChannelDropout | None = None
        if use_channel_dropout:
            self.channel_dropout = ChannelDropout(
                drop_prob=channel_dropout_prob,
            )

        # Difference Feature Attention (on decoder multi-scale outputs)
        self.dfa: DifferenceFeatureAttention | None = None
        if use_dfa:
            self.dfa = DifferenceFeatureAttention(
                num_classes=out_channels,
                num_scales=4,
                gate_hidden=dfa_gate_hidden,
            )

    @staticmethod
    def _build_backbone(
        change_detection_model: str,
        in_channels: int,
        out_channels: int,
        **kwargs: Any,
    ) -> torch.nn.Module:
        """
        Instantiate the requested change-detection backbone.

        Args:
            change_detection_model: Registry key selecting the backbone
                (see ``_MODEL_REGISTRY``, e.g. 'changeformer_6' or 'changestar2').
            in_channels: Number of encoder input channels (post
                signed-difference concat).
            out_channels: Number of output classes.
            **kwargs: Extra keyword arguments forwarded to the backbone constructor,
                overriding the shared defaults in ``_DEFAULT_BACKBONE_KWARGS``.

        Returns:
            The instantiated backbone module.

        Raises:
            ValueError: If ``change_detection_model`` is not a known registry key.

        """
        try:
            backbone_cls = _MODEL_REGISTRY[change_detection_model]
        except KeyError as exc:
            known_models = ", ".join(sorted(_MODEL_REGISTRY))
            raise ValueError(
                f"Unknown change_detection_model={change_detection_model!r}. "
                f"Known models: {known_models}",
            ) from exc
        backbone_kwargs = {**_DEFAULT_BACKBONE_KWARGS, **kwargs}
        return backbone_cls(
            input_nc=in_channels,
            output_nc=out_channels,
            **backbone_kwargs,
        )

    def forward(
        self,
        x1: Tensor,
        x2: Tensor,
        sat_pass: Tensor | None = None,
        beam: Tensor | None = None,
        **metadata_kwargs: Tensor,
    ) -> list[Tensor]:
        """
        Forward pass of the model.

        Pipeline order:
            1. FiLM conditioning (metadata → per-channel scale/shift)
            2. CBAM (channel + spatial attention)
            3. Channel Dropout (training-only regularization)
            3b. Signed difference from raw SAR inputs (append signed x1-x2)
            4. Selected change-detection backbone
            5. DFA (gating on intermediate decoder outputs)

        Args:
            x1: Pre-image tensor [B, C, H, W].
            x2: Post-image tensor [B, C, H, W].
            sat_pass: [B] integer tensor for satellite pass (0=ASC, 1=DESC).
            beam: [B] integer tensor for beam (0=A, 1=B, 2=C, 3=D).
            **metadata_kwargs: Additional metadata fields (e.g. season=[B]).

        Returns:
            List of output tensors (one per decoder head + final).

        """
        # Keep raw inputs for the physically meaningful signed difference
        x1_raw = x1
        x2_raw = x2

        # 1. FiLM conditioning
        if (
            self.film_conditioner is not None
            and sat_pass is not None
            and beam is not None
        ):
            x1 = self.film_conditioner(x1, sat_pass, beam, **metadata_kwargs)
            x2 = self.film_conditioner(x2, sat_pass, beam, **metadata_kwargs)

        # 2. CBAM attention
        if self.cbam is not None:
            x1 = self.cbam(x1)
            x2 = self.cbam(x2)

        # 3. Channel Dropout
        # Use the same mask for pre/post and for the raw inputs used to build diff.
        # This prevents a dropped SAR band from being reintroduced via diff.
        if self.training and self.channel_dropout is not None:
            shared_mask = self.channel_dropout.generate_shared_mask(
                x1.shape[1], x1.device
            )
            x1 = self.channel_dropout(x1, mask=shared_mask)
            x2 = self.channel_dropout(x2, mask=shared_mask)
            x1_raw = self.channel_dropout(x1_raw, mask=shared_mask)
            x2_raw = self.channel_dropout(x2_raw, mask=shared_mask)

        # 3b. Signed difference from the RAW SAR inputs.
        # Convention for x1=pre and x2=post:
        #   diff > 0 -> backscatter decreased after the event
        #   diff < 0 -> backscatter increased after the event
        if self.signed_difference is not None:
            diff = self.signed_difference.compute_difference(x1_raw, x2_raw)
            x1 = torch.cat((x1, diff), dim=1)
            x2 = torch.cat((x2, diff), dim=1)

        # 4. Selected change-detection backbone
        outputs = self.change_detection_model(x1, x2)

        # 5. DFA
        if self.dfa is not None and isinstance(outputs, list):
            outputs = self.dfa(outputs)

        return outputs


def _print_output_shape(label: str, outputs: Tensor | list[Tensor]) -> None:
    """Print the shape of the final decoder head output for a smoke-test run."""
    final_output = outputs[-1] if isinstance(outputs, list) else outputs
    print(f"{label:<18}- outputs.shape: {final_output.shape}")  # noqa: T201


if __name__ == "__main__":
    x1 = torch.randn(2, 9, 128, 128)
    x2 = torch.randn(2, 9, 128, 128)
    sat_pass = torch.tensor([0, 1])
    beam = torch.tensor([0, 1])

    # Without any conditioning
    model = ChangeDetectionModel(
        change_detection_model="changeformer_6",
        in_channels=9,
        out_channels=2,
    )
    _print_output_shape("Without extras", model(x1, x2))

    # Benchmark reference backbone
    model_cs2 = ChangeDetectionModel(
        change_detection_model="changestar2",
        in_channels=9,
        out_channels=2,
    )
    _print_output_shape("ChangeStar2", model_cs2(x1, x2))

    # FiLM metadata conditioning
    model_film = ChangeDetectionModel(
        change_detection_model="changeformer_6",
        in_channels=9,
        out_channels=2,
        use_metadata_film=True,
    )
    _print_output_shape("With FiLM", model_film(x1, x2, sat_pass=sat_pass, beam=beam))

    # CBAM channel/spatial attention
    model_cbam = ChangeDetectionModel(
        change_detection_model="changeformer_6",
        in_channels=9,
        out_channels=2,
        use_cbam=True,
    )
    _print_output_shape("With CBAM", model_cbam(x1, x2))

    # Channel Dropout (training mode)
    model_cd = ChangeDetectionModel(
        change_detection_model="changeformer_6",
        in_channels=9,
        out_channels=2,
        use_channel_dropout=True,
        channel_dropout_prob=0.2,
    )
    model_cd.train()
    _print_output_shape("With ChannelDrop", model_cd(x1, x2))

    # Difference Feature Attention
    model_dfa = ChangeDetectionModel(
        change_detection_model="changeformer_6",
        in_channels=9,
        out_channels=2,
        use_dfa=True,
    )
    _print_output_shape("With DFA", model_dfa(x1, x2))

    # Signed difference (raw: appends 9 signed-diff channels -> encoder sees 18)
    model_sd = ChangeDetectionModel(
        change_detection_model="changeformer_6",
        in_channels=9,
        out_channels=2,
        use_signed_difference=True,
    )
    _print_output_shape("With SignedDiff", model_sd(x1, x2))

    # Signed difference (projected to 3 channels + tanh normalize)
    model_sdp = ChangeDetectionModel(
        change_detection_model="changeformer_6",
        in_channels=9,
        out_channels=2,
        use_signed_difference=True,
        signed_difference_channels=3,
        signed_difference_normalize=True,
    )
    _print_output_shape("With SignedDiffP", model_sdp(x1, x2))

    # All modules combined
    model_all = ChangeDetectionModel(
        change_detection_model="changeformer_6",
        in_channels=9,
        out_channels=2,
        use_metadata_film=True,
        use_cbam=True,
        use_channel_dropout=True,
        channel_dropout_prob=0.15,
        use_dfa=True,
    )
    model_all.train()
    _print_output_shape(
        "With ALL modules",
        model_all(x1, x2, sat_pass=sat_pass, beam=beam),
    )
