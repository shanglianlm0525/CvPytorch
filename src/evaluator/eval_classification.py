# !/usr/bin/env python
# -- coding: utf-8 --
# @Time : 2020/11/26 8:57
# @Author : liumin
# @File : eval_classification.py

import numpy as np
import torch
from .base_evaluator import BaseEvaluator


class ClassificationEvaluator(BaseEvaluator):
    def __init__(self, dataset):
        self.dataset = dataset
        self.num_class = dataset.num_classes
        self.dictionary = dataset.dictionary
        self.gt_labels = []
        self.pred_labels = []
        self.count = 0

    def Accuracy(self):
        all_acc = {}
        for idx, d in enumerate(self.dictionary):
            for _label, _weight in d.items():
                all_acc[_label] = (np.equal(self.gt_labels, self.pred_labels) & np.equal(self.gt_labels, idx)).sum() / (
                            np.equal(self.gt_labels, idx).sum() + 1e-6)
        return all_acc

    def Mean_Accuracy(self):
        correct = np.equal(self.gt_labels, self.pred_labels).sum()
        accuracy = correct/(len(self.gt_labels)+1e-6)
        return accuracy

    def evaluate(self):
        import torch.distributed as dist

        labels = np.asarray(self.gt_labels, dtype=np.int64)
        predictions = np.asarray(self.pred_labels, dtype=np.int64)
        total = np.bincount(labels, minlength=self.num_class)
        correct = np.bincount(labels[labels == predictions], minlength=self.num_class)
        if dist.is_available() and dist.is_initialized():
            device = "cuda" if dist.get_backend() == "nccl" else "cpu"
            counts = torch.as_tensor(np.stack((total, correct)), device=device)
            dist.all_reduce(counts)
            total, correct = counts.cpu().numpy()
        if not total.sum():
            return None
        performances = {
            label: correct[idx] / max(total[idx], 1)
            for idx, entry in enumerate(self.dictionary) for label in entry
        }
        performances['performance'] = performances['mAcc'] = correct.sum() / total.sum()
        return performances

    def update(self, gt_label, pred_label):
        assert gt_label.shape == pred_label.shape
        gt_label = gt_label.data.cpu().tolist()
        pred_label = pred_label.data.cpu().tolist()
        self.gt_labels.extend(gt_label)
        self.pred_labels.extend(pred_label)
        self.count += 1

    def reset(self):
        self.gt_labels = []
        self.pred_labels = []
        self.count = 0
