"""Every config in configs/ must build its model, transforms, loss, optimizer and LR scheduler, and the checkpoint
of a training run must be all that export.py needs
"""

import json
import sys
from pathlib import Path

import onnxruntime as ort
import pytest
import torch
from PIL import Image

import export
import train
from src.augmentations import build_transforms
from src.config_parser import load_config
from src.metrics import METRICS, PLOTS
from src.models import MODELS
from src.trainers import ClassifierTrainer
from tests.conftest import NUM_CLS

CONFIGS = sorted((Path(__file__).parents[1] / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.name)
def test_config_builds(path, tmp_path):
    config = load_config(str(path), ["trainer.use_tensorboard=false"])
    model_args = dict(config.model.args)
    if "pretrained_weights" in model_args:
        model_args["pretrained_weights"] = None  # offline; the weights don't change the model's shapes
    model = MODELS[config.model.type](**model_args, num_classes=NUM_CLS).eval()  # as train.py builds it
    _, eval_transform, _ = build_transforms(config.dataset.preprocess)

    with torch.inference_mode():  # the model takes the eval transform's output, e.g. one channel for MNIST
        logits = model(eval_transform(Image.new("RGB", (64, 48))).unsqueeze(0))
    assert logits.shape == (1, NUM_CLS)
    ClassifierTrainer(config, model, str(tmp_path), torch.device("cpu"))  # the loss, optimizer and LR scheduler
    assert set(config.metrics.val) | set(config.metrics.test) <= METRICS.keys() | PLOTS.keys()


def test_export_gets_the_class_count_and_preprocess_from_training(tmp_path, monkeypatch, create_and_save_dummy_imgs):
    """The class count comes from the class dirs, and the preprocess from the checkpoint, also when -o changed it"""
    for split in ("train", "valid", "test"):
        create_and_save_dummy_imgs(str(tmp_path / "data" / split), n_cls=3, n_imgs_p_cls=2)
    overrides = [
        f"save_dir={tmp_path}",
        f"dataset.args.root={tmp_path / 'data'}",
        "dataset.preprocess.args.weights=ResNet50_Weights.IMAGENET1K_V2",  # resizes to 232, the config's weights to 256
        "model.args.backbone=resnet18",
        "model.args.pretrained_weights=null",
        "trainer.epochs=1",
        "trainer.use_tensorboard=false",
        "dataloader.batch_size=2",
        "dataloader.num_workers=0",
    ]
    config_path = str(Path(__file__).parents[1] / "configs" / "classifier_cpu_config.yaml")
    monkeypatch.setattr(sys, "argv", ["train.py", "--cfg", config_path, "--id", "train", "-o", *overrides])
    train.main()
    runs = tmp_path / "image_classifier"
    monkeypatch.setattr(sys, "argv", ["export.py", "--id", "export", "-w", str(runs / "train" / "models" / "last.pth")])
    export.main()

    session = ort.InferenceSession(str(runs / "export" / "models" / "model.onnx"))
    metadata = session.get_modelmeta().custom_metadata_map
    assert session.get_outputs()[0].shape[1] == 3
    assert json.loads(metadata["classes"]) == ["class_0", "class_1", "class_2"]
    assert json.loads(metadata["preprocess"])["resize_size"] == 232
