# !/usr/bin/env python
# -- coding: utf-8 --
# @Time : 2021/1/4 18:51
# @Author : liumin
# @File : trainer.py

import argparse
import math
import os
from collections import defaultdict

import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.utils.data.dataloader import default_collate
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import RandomSampler, SequentialSampler

from importlib import import_module
from datetime import datetime
from copy import deepcopy
import torch.backends.cudnn as cudnn
import numpy as np
import torch.distributed as dist

from torch.cuda import amp
from torch.nn import SyncBatchNorm
from torch.nn.parallel import DistributedDataParallel as DDP

from src.utils.config import CommonConfiguration
from src.utils.model_io import build_model, load_dictionary
from src.utils.early_stopping import EarlyStopping
from src.utils.ema import ModelEMA
from src.utils.global_logger import logger
from src.utils.timer import Timer
from src.utils.tensorboard import DummyWriter
from src.utils.checkpoints import Checkpoints
from src.utils.distributed import init_distributed, reduce_dict, is_main_process
from src.evaluator import build_evaluator
from src.utils.distributed import LossLogger
from src.optimizers import build_optimizer, get_current_lr
from src.lr_schedulers import build_lr_scheduler
from src.data.transforms import build_transforms, build_targets_transforms
from src.utils.freeze import freeze_models
from src.lr_schedulers.warmup import get_warmup_lr
from src.data.datasets.prefetch_dataLoader import PrefetchDataLoader
from src.utils.torch_utils import setup_seed

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
torch.set_default_tensor_type(torch.FloatTensor)


class Trainer:
    def __init__(self, cfg):
        setup_seed(1029)
        self.cfg = cfg
        self.start_epoch = -1
        self.optimizer_steps = 0
        self.batch_scheduler = None
        self.n_iters_elapsed = 0
        self.timer = Timer()
        self.device = self.cfg.GPU_IDS
        self.batch_size = self.cfg.DATASET.TRAIN.BATCH_SIZE * len(self.cfg.GPU_IDS)

        self.n_iters_per_epoch = None
        self.iters_per_epoch = None
        if int(os.environ.get("RANK", 0)) == 0:
            self.experiment_id = self.experiment_id(self.cfg)
            self.ckpts = Checkpoints(logger, self.cfg.CHECKPOINT_DIR, self.experiment_id)
        else:
            self.ckpts = Checkpoints(logger)
        if int(os.environ.get("RANK", 0)) == 0:
            self.tb_writer = DummyWriter(log_dir="%s/%s" % (self.cfg.TENSORBOARD_LOG_DIR, self.experiment_id))

    def experiment_id(self, cfg):
        return f"{cfg.EXPERIMENT_NAME}#{cfg.USE_MODEL.CLASS.split('.')[-1]}#{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}"

    def _parser_dict(self):
        return load_dictionary(self.cfg)

    def _parser_transform(self, mode, type=''):
        cfg = self.cfg
        if type == 'target':
            return build_targets_transforms(cfg.DATASET.DICTIONARY_NAME, cfg.DATASET[mode.upper()].TARGET_TRANSFORMS,
                                            mode) if cfg.DATASET[mode.upper()].TARGET_TRANSFORMS is not None else None
        else:
            return build_transforms(cfg.DATASET.DICTIONARY_NAME, cfg.DATASET[mode.upper()].TRANSFORMS, mode)

    def _parser_datasets(self):
        cfg = self.cfg
        *dataset_str_parts, dataset_class_str = cfg.DATASET.CLASS.split(".")
        dataset_class = getattr(import_module(".".join(dataset_str_parts)), dataset_class_str)

        datasets = {x: dataset_class(data_cfg=cfg.DATASET[x.upper()], dictionary=self.dictionary,
                                     transform=self._parser_transform(x),
                                     target_transform=self._parser_transform(x, 'target'), stage=x) for x in
                    ['train', 'val']}

        data_samplers = defaultdict()
        if self.cfg.distributed:
            data_samplers['train'] = DistributedSampler(datasets['train'], shuffle=cfg.DATASET.TRAIN.SHUFFLE)
            data_samplers['val'] = range(dist.get_rank(), len(datasets['val']), dist.get_world_size())
        else:
            data_samplers['train'] = RandomSampler(datasets['train'])
            data_samplers['val'] = SequentialSampler(datasets['val'])

        dataloaders = {
            x: PrefetchDataLoader(datasets[x], batch_size=cfg.DATASET[x.upper()].BATCH_SIZE, sampler=data_samplers[x],
                                  num_workers=cfg.DATASET[x.upper()].NUM_WORKER,
                                  collate_fn=dataset_class.collate_fn if hasattr(dataset_class,
                                                                                 'collate_fn') else default_collate,
                                  pin_memory=True, drop_last=(x == 'train')) for x in ['train', 'val']}
        dataset_sizes = {x: len(datasets[x]) for x in ['train', 'val']}
        return datasets, dataloaders, data_samplers, dataset_sizes

    def _parser_performance(self, datasets):
        performanceLogger = {x: build_evaluator(self.cfg, datasets[x]) for x in ['train', 'val']}
        # performanceLogger = build_evaluator(self.cfg, datasets['val'])
        return performanceLogger

    def _parser_losses(self):
        lossLogger = LossLogger()
        return lossLogger

    def _parser_model(self):
        model = build_model(self.cfg, self.dictionary)

        if self.cfg.distributed:
            model = SyncBatchNorm.convert_sync_batchnorm(model).cuda()
        else:
            model = model.cuda()

        return model

    def clip_grad(self, model):
        if self.cfg.GRAD_CLIP.TYPE == "norm":
            clip_method = clip_grad_norm_
        elif self.cfg.GRAD_CLIP.TYPE == "value":
            clip_method = clip_grad_value_
        else:
            raise ValueError(
                f"Only support 'norm' and 'value' as the grad_clip type, but {self.cfg.GRAD_CLIP.TYPE} is given."
            )

        clip_method(model.parameters(), self.cfg.GRAD_CLIP.VALUE)

    def run_step(self, epoch, iter, scaler, model, sample, optimizer, lossLogger, performanceLogger, prefix, accumulation_size=1, update=True):
        cfg = self.cfg
        '''
            Training step including forward
            :param model: model to train
            :param sample: a batch of input data
            :param optimizer:
            :param lossLogger:
            :param performanceLogger:
            :param prefix: train or val or infer
            :return: losses, predicts
        '''
        imgs, targets = sample['image'], sample['target']
        imgs = list(img.cuda() for img in imgs) if isinstance(imgs, list) else imgs.cuda()
        if isinstance(targets, list):
            if isinstance(targets[0], torch.Tensor):
                targets = [t.cuda() for t in targets]
            elif isinstance(targets[0], np.ndarray):
                targets = [torch.from_numpy(t).cuda() for t in targets]
            else:
                targets = [{k: v.cuda() for k, v in t.items()} for t in targets]
        elif isinstance(targets, dict):
            for (k, v) in targets.items():
                if isinstance(v, torch.Tensor):
                    targets[k] = v.cuda()
                elif isinstance(v, list):
                    if isinstance(v[0], torch.Tensor):
                        targets[k] = [t.cuda() for t in v]
                    elif isinstance(v[0], np.ndarray):
                        targets[k] = [torch.from_numpy(t).cuda() for t in v]
        else:
            targets = targets.cuda()

        if prefix == 'train':
            # Autocast
            with amp.autocast(enabled=cfg.AMP):
                out = model(imgs, targets, prefix, epoch_num=epoch, step_num=iter)
                if not isinstance(out, tuple):
                    losses, predicts = out, None
                else:
                    losses, predicts = out

            # Scales loss.  Calls backward() on scaled loss to create scaled gradients.
            # Backward passes under autocast are not recommended.
            # Backward ops run in the same dtype autocast chose for corresponding forward ops.
            scaler.scale(losses["loss"] / accumulation_size).backward()

            if update:
                if self.cfg.GRAD_CLIP and self.cfg.GRAD_CLIP.VALUE:
                    scaler.unscale_(optimizer)
                    self.clip_grad(model)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= previous_scale:
                    self.optimizer_steps += 1
                    if self.batch_scheduler is not None:
                        self.batch_scheduler.step()
                    if cfg.EMA and hasattr(self, "ema"):
                        self.ema.update(model)
        else:
            out = model(imgs, targets, prefix)
            if not isinstance(out, tuple):
                losses, predicts = None, out
            else:
                losses, predicts = out

        if lossLogger is not None:
            if losses is not None:
                if self.cfg.distributed and prefix == "train":
                    # reduce losses over all GPUs for logging purposes
                    loss_dict_reduced = reduce_dict(losses)
                    lossLogger.update(**loss_dict_reduced)
                    del loss_dict_reduced
                else:
                    lossLogger.update(**losses)

        if performanceLogger is not None:
            if predicts is not None:
                performanceLogger.update(targets, predicts)
                del predicts

        del imgs, targets
        return losses

    def warm_up(self, scaler, model, dataloader, cfg, prefix='train'):
        optimizer = build_optimizer(cfg, model)
        model.train()

        cur_iter = 0
        while cur_iter < cfg.WARMUP.ITERS:
            for i, sample in enumerate(dataloader):
                cur_iter += 1
                lr = get_warmup_lr(cur_iter, cfg)
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr
                losses = self.run_step(None, cur_iter, scaler, model, sample, optimizer, None, None, prefix)

                if is_main_process():
                    template = "[iter {}/{}, lr {}] Total train loss: {:.4f} \n" "{}"
                    logger.info(
                        template.format(
                            cur_iter, cfg.WARMUP.ITERS, round(get_current_lr(optimizer), 6),
                            losses["loss"].item(),
                            "\n".join(
                                ["{}: {:.4f}".format(n, l.item()) for n, l in losses.items() if n != "loss"]),
                        )
                    )
                if cur_iter >= cfg.WARMUP.ITERS:
                    break
        del optimizer

    def run(self):
        ## init distributed
        self.cfg = init_distributed(self.cfg)
        cfg = self.cfg
        # cfg.print()

        ## parser_dict
        self.dictionary = self._parser_dict()

        ## parser_datasets

        datasets, dataloaders, data_samplers, dataset_sizes = self._parser_datasets()

        self.iters_per_epoch = len(dataloaders['train'])
        if not self.iters_per_epoch:
            raise ValueError('Training requires at least one full batch')

        ## parser_losses
        lossLogger = self._parser_losses()

        ## parser_performance
        performanceLogger = self._parser_performance(datasets)

        ## parser_model
        model_ft = self._parser_model()
        print(model_ft)

        # EMA

        # Scale learning rate based on global batch size
        if cfg.SCALE_LR:
            cfg.INIT_LR = cfg.INIT_LR * float(self.batch_size) / cfg.SCALE_LR

        scaler = amp.GradScaler(enabled=cfg.AMP)
        stopper = EarlyStopping(patience=cfg.PATIENCE)
        ## parser_optimizer
        optimizer_ft = build_optimizer(cfg, model_ft)

        ## parser_lr_scheduler
        accumulate = cfg.ACCUMULATE_STEPS if cfg.ACCUMULATE else 1
        steps = (self.iters_per_epoch + accumulate - 1) // accumulate
        lr_scheduler_ft = build_lr_scheduler(cfg, steps, optimizer_ft)
        self.batch_scheduler = lr_scheduler_ft if cfg.LR_SCHEDULER.TYPE in ('OneCycleLR', 'CyclicLR', 'PolyLR') else None

        if cfg.distributed:
            model_ft = DDP(model_ft, device_ids=[cfg.local_rank], output_device=(cfg.local_rank))

        if not cfg.RESUME and cfg.WARMUP.NAME is not None and cfg.WARMUP.ITERS:
            logger.info('Start warm-up ... ')
            self.warm_up(scaler, model_ft, dataloaders['train'], cfg)
            logger.info('finish warm-up!')

        if cfg.EMA:
            self.ema = ModelEMA(model_ft)

        # Freeze
        freeze_models(model_ft)

        online_model = model_ft.module if cfg.distributed else model_ft
        if cfg.RESUME:
            state = self.ckpts.resume_checkpoint(
                cfg.PRETRAIN_MODEL, online_model, optimizer_ft, lr_scheduler_ft, scaler,
                self.ema if cfg.EMA else None)
            self.start_epoch = state["epoch"]
            self.n_iters_elapsed = state.get("global_step", 0)
            self.optimizer_steps = state.get("optimizer_steps", 0)
        elif cfg.PRETRAIN_MODEL:
            self.ckpts.load_checkpoint(cfg.PRETRAIN_MODEL, online_model)
            if cfg.EMA:
                self.ema = ModelEMA(online_model)
        ## vis network graph
        if self.cfg.TENSORBOARD_MODEL and False:
            self.tb_writer.add_graph(model_ft, (model_ft.dummy_input.cuda()))

        best_acc = float("-inf")
        best_perf_rst = None
        for epoch in range(self.start_epoch + 1, self.cfg.N_MAX_EPOCHS):
            if cfg.distributed:
                dataloaders['train'].sampler.set_epoch(epoch)
            self.train_epoch(scaler, epoch, model_ft, dataloaders['train'], lossLogger, performanceLogger['train'],
                             optimizer_ft)
            if self.batch_scheduler is None and cfg.LR_SCHEDULER.TYPE != "ReduceLROnPlateau":
                lr_scheduler_ft.step()

            if self.cfg.DATASET.VAL and (
                    not (epoch + 1) % cfg.EVALUATOR.EVAL_INTERVALS or epoch == self.cfg.N_MAX_EPOCHS - 1):
                acc, perf_rst = self.val_epoch(epoch, self.ema.ema if cfg.EMA else online_model, dataloaders['val'],
                                               lossLogger, performanceLogger['val'])

                if cfg.LR_SCHEDULER.TYPE == "ReduceLROnPlateau":
                    lr_scheduler_ft.step(acc)
                if is_main_process() and best_acc < acc:
                    self.ckpts.autosave_checkpoint(self.ema.ema if cfg.EMA else online_model, epoch, 'best')
                    best_acc, best_perf_rst = acc, perf_rst
                stop = stopper(epoch=epoch, fitness=acc)
            else:
                stop = False
            if cfg.distributed:
                flag = torch.tensor(stop, device=torch.device("cuda", torch.cuda.current_device()))
                dist.broadcast(flag, src=0)
                stop = bool(flag.item())
            if is_main_process() and (stop or epoch + 1 == cfg.N_MAX_EPOCHS or
                                        (epoch + 1) % cfg.N_EPOCHS_TO_SAVE_MODEL == 0):
                self.ckpts.autosave_checkpoint(
                    online_model, epoch, 'last', optimizer_ft,
                    scheduler=lr_scheduler_ft.state_dict(), scaler=scaler.state_dict(),
                    ema=self.ema.ema.state_dict() if cfg.EMA else None,
                    ema_updates=self.ema.updates if cfg.EMA else 0,
                    global_step=self.n_iters_elapsed, optimizer_steps=self.optimizer_steps)
            if stop:
                break

        if best_perf_rst is not None:
            logger.info(best_perf_rst.replace("(val)", "(best)"))

        if is_main_process():
            self.tb_writer.close()

        if cfg.distributed:
            dist.destroy_process_group()
        torch.cuda.empty_cache()


    def train_epoch(self, scaler, epoch, model, dataloader, lossLogger, performanceLogger, optimizer, prefix="train"):
        cfg = self.cfg
        model.train()

        lossLogger.reset()
        performanceLogger.reset()

        num_iters = len(dataloader)
        for i, sample in enumerate(dataloader):
            self.n_iters_elapsed += 1
            self.timer.tic()
            window = cfg.ACCUMULATE_STEPS if cfg.ACCUMULATE else 1
            size = min(window, num_iters - (i // window) * window)
            self.run_step(epoch, epoch * self.iters_per_epoch + i, scaler, model, sample,
                          optimizer, lossLogger, performanceLogger, prefix,
                          accumulation_size=size, update=i % window + 1 == size)
            torch.cuda.synchronize()
            self.timer.toc()

            if (i + 1) % self.cfg.N_ITERS_TO_DISPLAY_STATUS == 0:
                if is_main_process():
                    template = "[epoch {}/{}, iter {}/{}, lr {}] Total train loss: {:.4f} " "(ips = {:.2f})\n" "{}"
                    logger.info(
                        template.format(
                            epoch, self.cfg.N_MAX_EPOCHS - 1, i, num_iters - 1,
                            round(get_current_lr(optimizer), 6),
                            lossLogger.meters["loss"].value,
                                   self.batch_size * self.cfg.N_ITERS_TO_DISPLAY_STATUS / self.timer.diff,
                            "\n".join(
                                ["{}: {:.4f}".format(n, l.value) for n, l in lossLogger.meters.items() if n != "loss"]),
                        )
                    )

        performances = performanceLogger.evaluate()
        if self.cfg.TENSORBOARD and is_main_process():
            # Logging train losses
            [self.tb_writer.add_scalar(f"loss/{prefix}_{n}", l.global_avg, epoch) for n, l in lossLogger.meters.items()]
            if performances is not None and len(performances):
                [self.tb_writer.add_scalar(f"performance/{prefix}_{k}", v, epoch) for k, v in performances.items()]

        if self.cfg.TENSORBOARD_WEIGHT and False:
            for name, param in model.named_parameters():
                layer, attr = os.path.splitext(name)
                attr = attr[1:]
                self.tb_writer.add_histogram("{}/{}".format(layer, attr), param, epoch)


    @torch.no_grad()
    def val_epoch(self, epoch, model, dataloader, lossLogger, performanceLogger, prefix="val"):
        model.eval()
        if self.cfg.distributed:
            for buffer in model.buffers():
                dist.broadcast(buffer, src=0)

        lossLogger.reset()
        performanceLogger.reset()

        with torch.no_grad():
            for sample in dataloader:
                self.run_step(epoch, None, None, model, sample, None, lossLogger, performanceLogger, prefix)

        performances = performanceLogger.evaluate()
        perf_log = str(performances)
        if self.cfg.TENSORBOARD and is_main_process():
            # Logging val Loss
            if len(lossLogger.meters):
                [self.tb_writer.add_scalar(f"loss/{prefix}_{n}", l.global_avg, epoch) for n, l in
                 lossLogger.meters.items()]
            if performances is not None and len(performances):
                # Logging val performances
                [self.tb_writer.add_scalar(f"performance/{prefix}_{k}", v, epoch) for k, v in performances.items()]

        if is_main_process():
            if len(lossLogger.meters) < 1:
                logger.info("[epoch {}] Total {} loss : {:.4f} " "\n".format(epoch, prefix, 0))
            else:
                template = "[epoch {}] Total {} loss : {:.4f} " "\n" "{}"
                logger.info(
                    template.format(
                        epoch, prefix, lossLogger.meters["loss"].global_avg,
                        "\n".join(
                            ["{}: {:.4f}".format(n, l.global_avg) for n, l in lossLogger.meters.items() if
                             n != "loss"]),
                    )
                )

            perf_log = f"\n------------ Performances ({prefix}) ----------\n"
            for k, v in performances.items():
                perf_log += "{:}: {:.4f}\n".format(k, v)
            perf_log += "------------------------------------\n"
            logger.info(perf_log)

        if not performances:
            raise RuntimeError('Validation did not produce performance metrics')
        acc = performances['performance']

        return acc, perf_log


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generic Pytorch-based Training Framework')
    # parser.add_argument('--setting', default='conf/cityscapes_stdc.yml', help='The path to the configuration file.')
    # parser.add_argument('--setting', default='conf/cityscapes_deeplabv3plus.yml', help='The path to the configuration file.')
    # parser.add_argument('--setting', default='conf/cityscapes_deeplabv3.yml', help='The path to the configuration file.')
    # parser.add_argument('--setting', default='conf/voc_deeplabv3plus.yml', help='The path to the configuration file.')
    # parser.add_argument('--setting', default='conf/seg/segnext/cityscapes_segnext_l.yml', help='The path to the configuration file.')
    # parser.add_argument('--setting', default='conf/seg/pspnet/cityscapes_pspnet_r50.yml', help='The path to the configuration file.')
    parser.add_argument('--setting', default='conf/det/yolov5/coco_yolov5_s.yml',
                        help='The path to the configuration file.')
    # parser.add_argument('--setting', default='conf/camvid_enet.yml', help='The path to the configuration file.')
    # parser.add_argument('--setting', default='conf/coco_maskrcnn.yml', help='The path to the configuration file.')
    # parser.add_argument('--setting', default='conf/pennfudan_maskrcnn.yml', help='The path to the configuration file.')
    # parser.add_argument('--setting', default='conf/coco_yolov5_s.yml', help='The path to the configuration file.')
    # parser.add_argument('--setting', default='conf/coco_yolov6_s.yml', help='The path to the configuration file.')
    # parser.add_argument('--setting', default='conf/coco_yolov7.yml', help='The path to the configuration file.')
    # parser.add_argument('--setting', default='conf/coco_yolox_s.yml', help='The path to the configuration file.')
    # parser.add_argument('--setting', default='conf/visdrone_yolov5.yml', help='The path to the configuration file.')
    # parser.add_argument('--setting', default='conf/coco_yolox_s.yml', help='The path to the configuration file.')

    # distributed training parameters
    parser.add_argument("--local_rank", default=0, type=int)

    args = parser.parse_args()
    cfg = CommonConfiguration.from_yaml(args.setting)
    cfg.local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))

    if is_main_process():
        logger.info('Loaded configuration file: {}'.format(args.setting))
        logger.info('Use gpu ids: {}'.format(cfg.GPU_IDS))

    trainer = Trainer(cfg)
    logger.info('Begin to training ...')
    trainer.run()

    if is_main_process():
        logger.info('finish!')
    torch.cuda.empty_cache()
