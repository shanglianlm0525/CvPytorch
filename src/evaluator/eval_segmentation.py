# !/usr/bin/env python
# -- coding: utf-8 --
# @Time : 2020/9/15 14:18
# @Author : liumin
# @File : eval_segmentation.py

import torch
import numpy as np
from .base_evaluator import BaseEvaluator

np.seterr(divide='ignore', invalid='ignore')

def torch_nanmean(x):
    num = torch.where(torch.isnan(x), torch.full_like(x, 0), torch.full_like(x, 1)).sum()
    value = torch.where(torch.isnan(x), torch.full_like(x, 0), x).sum()
    return value / num


class SegmentationEvaluator(BaseEvaluator):
    def __init__(self, dataset):
        self.dataset = dataset
        self.num_class = dataset.num_classes
        self.dictionary = dataset.dictionary
        self.reset()

    def Pixel_Accuracy(self):
        Acc = np.diag(self.confusion_matrix).sum() / self.confusion_matrix.sum()
        return Acc

    def Mean_Pixel_Accuracy(self):
        Acc = np.diag(self.confusion_matrix) / self.confusion_matrix.sum(axis=1)
        mAcc = np.nanmean(Acc)
        return mAcc

    def Mean_Intersection_over_Union(self):
        MIoU = np.diag(self.confusion_matrix) / (
                    np.sum(self.confusion_matrix, axis=1) + np.sum(self.confusion_matrix, axis=0) -
                    np.diag(self.confusion_matrix))
        # print('Class IoU', MIoU)
        MIoU = np.nanmean(MIoU)
        return MIoU

    def Frequency_Weighted_Intersection_over_Union(self):
        freq = np.sum(self.confusion_matrix, axis=1) / np.sum(self.confusion_matrix)
        iu = np.diag(self.confusion_matrix) / (
                    np.sum(self.confusion_matrix, axis=1) + np.sum(self.confusion_matrix, axis=0) -
                    np.diag(self.confusion_matrix))
        FWIoU = (freq[freq > 0] * iu[freq > 0]).sum()
        return FWIoU

    def _generate_matrix(self, gt_image, pre_image):
        mask = (gt_image >= 0) & (gt_image < self.num_class)
        label = self.num_class * gt_image[mask].astype('int') + pre_image[mask]
        count = np.bincount(label, minlength=self.num_class**2)
        confusion_matrix = count.reshape(self.num_class, self.num_class)
        return confusion_matrix

    def evaluate(self):
        import torch.distributed as dist

        matrix = self.confusion_matrix
        if dist.is_available() and dist.is_initialized():
            device = "cuda" if dist.get_backend() == "nccl" else "cpu"
            merged = torch.as_tensor(matrix.copy(), device=device)
            dist.all_reduce(merged)
            self.confusion_matrix = merged.cpu().numpy()
        if not self.confusion_matrix.sum():
            self.confusion_matrix = matrix
            return None
        performances = {}
        performances['Acc'] = self.Pixel_Accuracy()
        performances['mAcc'] = self.Mean_Pixel_Accuracy()
        performances['mIoU'] = self.Mean_Intersection_over_Union()
        performances['FWIoU'] = self.Frequency_Weighted_Intersection_over_Union()
        performances['performance'] = performances['mIoU']
        self.confusion_matrix = matrix
        return performances

    def update(self, gt_image, pre_image):
        assert gt_image.shape == pre_image.shape
        gt_image = gt_image.data.cpu().numpy()
        pre_image = pre_image.data.cpu().numpy()
        self.confusion_matrix += self._generate_matrix(gt_image, pre_image)
        self.count += 1

    def reset(self):
        self.confusion_matrix = np.zeros((self.num_class,) * 2)
        self.count = 0
