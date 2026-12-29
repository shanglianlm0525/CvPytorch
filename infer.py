import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.transforms import build_transforms
from src.utils.model_io import load_model
from src.utils.palette import CityScpates_palette


class SegmentationImages(Dataset):
    def __init__(self, root, indices, transform):
        self.paths = ([root / line.strip() for line in indices.read_text().splitlines() if line.strip()]
                      if indices else sorted(path for path in root.rglob("*")
                                             if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}))
        if not self.paths:
            raise ValueError(f"No images found in {root}")
        self.root = root.resolve()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read image {path}")
        sample = dict(image=image, target=np.zeros(image.shape[:2], dtype=np.uint8))
        return self.transform(sample)["image"], str(path.resolve().relative_to(self.root))


@torch.inference_mode()
def predict(args):
    device = torch.device(args.device)
    cfg, model = load_model(args.setting, args.model_path, device)
    if cfg.DATASET.DICTIONARY_NAME != "SEG_CLASSES":
        raise ValueError("This image-to-mask CLI requires a semantic segmentation configuration")
    data = cfg.DATASET.get("INFER") or cfg.DATASET.VAL
    transform = build_transforms(cfg.DATASET.DICTIONARY_NAME, data.TRANSFORMS, "val")
    dataset = SegmentationImages(args.dataset_dir, args.indices, transform)
    loader = DataLoader(dataset, batch_size=args.batch_size)
    for images, paths in loader:
        masks = model(images.to(device))
        if masks.ndim == 4:
            masks = masks.argmax(dim=1)
        for path, mask in zip(paths, masks.cpu().numpy()):
            output = args.imgs_savedir / Path(path).with_suffix(".png")
            output.parent.mkdir(parents=True, exist_ok=True)
            image = Image.fromarray(mask.astype(np.uint8))
            if "cityscapes" in cfg.DATASET.DICTIONARY.lower():
                image.putpalette(CityScpates_palette)
            image.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict semantic segmentation masks")
    parser.add_argument("--setting", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--indices", type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--imgs-savedir", "--save-dir", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    predict(parser.parse_args())
