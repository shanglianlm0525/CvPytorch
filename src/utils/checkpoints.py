# !/usr/bin/env python
# -- coding: utf-8 --
# @Time : 2020/6/12 9:15
# @Author : liumin
# @File : checkpoints1.py

import os
import torch

from src.utils.distributed import is_main_process


class Checkpoints():
    def __init__(self, logger=None, checkpoint_dir=None, experiment_id=None):
        self.logger = logger
        super(Checkpoints, self).__init__()
        self.checkpoint_dir = checkpoint_dir
        self.experiment_id = experiment_id
        self.checkpoint_path = self.get_checkpoint() if checkpoint_dir is not None else None

    def get_checkpoint(self):
        checkpoint_path = os.path.join(self.checkpoint_dir, self.experiment_id)
        # create checkpoint folder to save model
        os.makedirs(checkpoint_path, exist_ok=True)
        checkpoint_path = os.path.join(checkpoint_path, '{type}.pth')
        return checkpoint_path


    def load_checkpoint(self, save_path, model, optimizer=None):
        state = torch.load(save_path, map_location="cpu")
        weights = state.get("model", state)
        report = model.load_state_dict(weights, strict=False)
        self.logger.info(f"Loaded {save_path}. Missing: {report.missing_keys}. Unexpected: {report.unexpected_keys}")
        if optimizer is not None:
            optimizer.load_state_dict(state["optimizer"])
        return state.get("epoch", -1)

    def resume_checkpoint(self, path, model, optimizer, scheduler, scaler, ema=None):
        if not path:
            raise ValueError("RESUME requires PRETRAIN_MODEL to point to a checkpoint")
        state = torch.load(path, map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
        if "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        if ema is not None:
            ema.ema.load_state_dict(state.get("ema") or state["model"])
            ema.updates = state.get("ema_updates", 0)
        self.logger.info(f"Resumed checkpoint: {path}")
        return state

    def save_checkpoint(self, model, checkpoint_path, epoch=-1, type="last",
                        optimizer=None, **training_state):
        state = dict(epoch=epoch, model=model.state_dict(), **training_state)
        if optimizer is not None:
            state["optimizer"] = optimizer.state_dict()
        temporary = checkpoint_path + ".tmp"
        torch.save(state, temporary)
        os.replace(temporary, checkpoint_path)
        if type == "best":
            torch.save(state["model"], os.path.join(os.path.dirname(checkpoint_path), "deploy.pth"))
        self.logger.info(f"Checkpoint saved to {checkpoint_path}")

    def autosave_checkpoint(self, model, epoch, type, optimizer=None, **training_state):
        if is_main_process():
            self.save_checkpoint(model, self.checkpoint_path.format(type=type),
                                 epoch, type, optimizer, **training_state)
