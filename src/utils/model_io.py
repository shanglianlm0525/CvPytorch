from importlib import import_module
from inspect import Parameter, signature

import torch

from src.utils.config import CommonConfiguration


def import_class(path):
    module, name = path.rsplit(".", 1)
    return getattr(import_module(module), name)


def load_dictionary(cfg):
    data = cfg.DATASET
    classes = CommonConfiguration.from_yaml(data.DICTIONARY)[data.DICTIONARY_NAME]
    return classes if data.BACKGROUND_AS_CATEGORY else classes[1:]


def build_model(cfg, dictionary=None):
    if dictionary is None:
        dictionary = load_dictionary(cfg)
    model_class = import_class(cfg.USE_MODEL.CLASS)
    parameters = signature(model_class).parameters
    accepts_config = "model_cfg" in parameters or any(
        param.kind == Parameter.VAR_KEYWORD for param in parameters.values()
    )
    kwargs = {"model_cfg": cfg.USE_MODEL} if accepts_config else {}
    return model_class(dictionary=dictionary, **kwargs)


def load_model(setting, weights, device):
    cfg = CommonConfiguration.from_yaml(setting)
    backbone = cfg.USE_MODEL.get("BACKBONE")
    if backbone is not None and "pretrained" in backbone:
        backbone["pretrained"] = False
    model = build_model(cfg)
    state = torch.load(weights, map_location="cpu")
    model.load_state_dict(state.get("model", state))
    return cfg, model.to(device).eval()
