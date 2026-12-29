import argparse
from pathlib import Path
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.model_io import load_model


def parser():
    options = argparse.ArgumentParser()
    options.add_argument("--setting", required=True)
    options.add_argument("--weights", required=True, type=Path)
    options.add_argument("--output", type=Path)
    options.add_argument("--img-size", nargs=2, type=int, default=[640, 640])
    options.add_argument("--batch-size", type=int, default=1)
    options.add_argument("--device", default="cpu")
    return options


def prepare(opt):
    device = torch.device(f"cuda:{opt.device}" if str(opt.device).isdigit() else opt.device)
    _, model = load_model(opt.setting, opt.weights, device)
    return model, torch.zeros(opt.batch_size, 3, *opt.img_size, device=device)
