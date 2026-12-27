"""Regression test for the checkpoint used by the post-fit test pass."""

from pathlib import Path
from unittest.mock import Mock

import lightning.pytorch as pl
import pytest
import torch
from torch.utils.data import DataLoader

from geo_deep_learning import train
from geo_deep_learning.tasks_with_models import segmentation_unetplus as unet


def test_after_fit_restores_best_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test the saved weights even when configure_model rebuilds the network."""

    # Keep the real Lightning lifecycle and segmentation task, with a tiny encoder.
    def tiny_network(**_kwargs: object) -> torch.nn.Conv2d:
        network = torch.nn.Conv2d(1, 2, kernel_size=1)
        with torch.no_grad():
            network.weight.zero_()
            network.bias.zero_()
        return network

    monkeypatch.setattr(unet.smp, "UnetPlusPlus", tiny_network)
    model = unet.SegmentationUnetPlus(
        encoder="test",
        in_channels=1,
        num_classes=2,
        image_size=(4, 4),
        max_samples=0,
        loss=torch.nn.CrossEntropyLoss(),
    )
    model.configure_model()
    path = tmp_path / "best.ckpt"
    with torch.no_grad():
        model.model.bias.copy_(torch.tensor([2.0, -2.0]))
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": pl.__version__,
        },
        path,
    )
    # The final fit state has different predictions from the best checkpoint.
    with torch.no_grad():
        model.model.bias.zero_()

    cli = Mock(model=model)
    cli.trainer.checkpoint_callback.best_model_path = str(path)
    cli.datamodule.test_dataloader.return_value = DataLoader(
        [{"image": torch.ones(1, 4, 4), "mask": torch.zeros(4, 4, dtype=torch.long)}],
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_checkpointing=False,
    )
    monkeypatch.setattr(train, "TestMLFlowLogger", Mock())
    monkeypatch.setattr(train, "Trainer", Mock(return_value=trainer))
    train.GeoDeepLearningCLI.after_fit(cli)

    expected = torch.nn.functional.cross_entropy(
        torch.tensor([[2.0, -2.0]]),
        torch.tensor([0]),
    )
    torch.testing.assert_close(trainer.callback_metrics["test_loss"], expected)
