# !/usr/bin/env python
# -- coding: utf-8 --
# @Time : 2020/11/16 14:18
# @Author : liumin
# @File : eval_detection.py
import copy
import os
import json
import numpy as np
import torch
from pycocotools.cocoeval import COCOeval
from .base_evaluator import BaseEvaluator


def iou_2d(cubes_a, cubes_b):
    """
    numpy 计算IoU
    :param cubes_a: [N,(x1,y1,x2,y2)]
    :param cubes_b: [M,(x1,y1,x2,y2)]
    :return:  IoU [N,M]
    """
    # expands dim
    cubes_a = np.expand_dims(cubes_a, axis=1)  # [N,1,4]
    cubes_b = np.expand_dims(cubes_b, axis=0)  # [1,M,4]
    overlap = np.maximum(0.0,
                         np.minimum(cubes_a[..., 2:], cubes_b[..., 2:]) -
                         np.maximum(cubes_a[..., :2], cubes_b[..., :2]))  # [N,M,(w,h)]

    # overlap
    overlap = np.prod(overlap, axis=-1)  # [N,M]

    # compute area
    area_a = np.prod(cubes_a[..., 2:] - cubes_a[..., :2], axis=-1)
    area_b = np.prod(cubes_b[..., 2:] - cubes_b[..., :2], axis=-1)

    # compute iou
    iou = overlap / (area_a + area_b - overlap)
    return iou

def _compute_ap(recall, precision):
    """ Compute the average precision, given the recall and precision curves.
    Code originally from https://github.com/rbgirshick/py-faster-rcnn.
    # Arguments
        recall:    The recall curve (list).
        precision: The precision curve (list).
    # Returns
        The average precision as computed in py-faster-rcnn.
    """
    # correct AP calculation
    # first append sentinel values at the end
    mrec = np.concatenate(([0.], recall, [1.]))
    mpre = np.concatenate(([0.], precision, [0.]))

    # compute the precision envelope
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

    # to calculate area under PR curve, look for points
    # where X axis (recall) changes value
    i = np.where(mrec[1:] != mrec[:-1])[0]

    # and sum (\Delta recall) * prec
    ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    return ap

def sort_by_score(pred_boxes, pred_labels, pred_scores):
    score_seq = [(-score).argsort() for index, score in enumerate(pred_scores)]
    pred_boxes = [sample_boxes[mask] for sample_boxes, mask in zip(pred_boxes, score_seq)]
    pred_labels = [sample_boxes[mask] for sample_boxes, mask in zip(pred_labels, score_seq)]
    pred_scores = [sample_boxes[mask] for sample_boxes, mask in zip(pred_scores, score_seq)]
    return pred_boxes, pred_labels, pred_scores

class VOCEvaluator(BaseEvaluator):
    def __init__(self, dataset, iou_thread=0.5):
        self.dataset = dataset
        self.num_class = dataset.num_classes
        self.dictionary = dataset.dictionary
        self.iou_thread = iou_thread
        self.gt_labels = []
        self.gt_bboxes = []
        self.pred_labels = []
        self.pred_scores = []
        self.pred_bboxes = []
        self.count = 0

    def update(self, gt_targets, preds):
        for gt_target, pred in zip(gt_targets, preds):
            gt_bbox = gt_target['boxes'].cpu().numpy()
            gt_label = gt_target['labels'].cpu().numpy()

            pred_score = pred['scores'].cpu().numpy()
            pred_label = pred['labels'].cpu().numpy()
            pred_bbox = pred['boxes'].cpu().numpy()

            self.gt_labels.append(gt_label)
            self.gt_bboxes.append(gt_bbox)
            self.pred_scores.append(pred_score)
            self.pred_labels.append(pred_label)
            self.pred_bboxes.append(pred_bbox)
            self.count += 1

    def Precision(self):
        """
            :param gt_boxes: list of 2d array,shape[(a,(x1,y1,x2,y2)),(b,(x1,y1,x2,y2))...]
            :param gt_labels: list of 1d array,shape[(a),(b)...],value is sparse label index
            :param pred_boxes: list of 2d array, shape[(m,(x1,y1,x2,y2)),(n,(x1,y1,x2,y2))...]
            :param pred_labels: list of 1d array,shape[(m),(n)...],value is sparse label index
            :param pred_scores: list of 1d array,shape[(m),(n)...]
            :param iou_thread: eg. 0.5
            :param num_cls: eg. 4, total number of class including background which is equal to 0
            :return: a dict containing average precision for each cls
            """
        # self.pred_bboxes, self.pred_labels, self.pred_scores = sort_by_score(self.pred_bboxes, self.pred_labels, self.pred_scores)
        self.all_ap = {}
        for idx, d in enumerate(self.dictionary):
            for _label, _weight in d.items():
                if _label=='background':
                    continue
                # get samples with specific label
                true_label_loc = [sample_labels == idx for sample_labels in self.gt_labels]
                gt_single_cls = [sample_boxes[mask] for sample_boxes, mask in zip(self.gt_bboxes, true_label_loc)]
                # gt_single_cls = [sample_boxes[mask.squeeze(2), :] for sample_boxes, mask in zip(self.gt_bboxes, true_label_loc)]

                pred_label_loc = [sample_labels == idx for sample_labels in self.pred_labels]
                bbox_single_cls = [sample_boxes[mask] for sample_boxes, mask in zip(self.pred_bboxes, pred_label_loc)]
                scores_single_cls = [sample_scores[mask] for sample_scores, mask in
                                     zip(self.pred_scores, pred_label_loc)]

                fp = np.zeros((0,))
                tp = np.zeros((0,))
                scores = np.zeros((0,))
                total_gts = 0
                # loop for each sample
                for sample_gts, sample_pred_box, sample_scores in zip(gt_single_cls, bbox_single_cls,
                                                                      scores_single_cls):
                    total_gts = total_gts + len(sample_gts)
                    assigned_gt = []  # one gt can only be assigned to one predicted bbox
                    # loop for each predicted bbox
                    for index in np.argsort(-sample_scores, kind="stable"):
                        scores = np.append(scores, sample_scores[index])
                        if len(sample_gts) == 0:  # if no gts found for the predicted bbox, assign the bbox to fp
                            fp = np.append(fp, 1)
                            tp = np.append(tp, 0)
                            continue
                        pred_box = np.expand_dims(sample_pred_box[index], axis=0)
                        iou = iou_2d(sample_gts, pred_box)
                        gt_for_box = np.argmax(iou, axis=0)
                        max_overlap = iou[gt_for_box, 0]
                        if max_overlap >= self.iou_thread and gt_for_box not in assigned_gt:
                            fp = np.append(fp, 0)
                            tp = np.append(tp, 1)
                            assigned_gt.append(gt_for_box)
                        else:
                            fp = np.append(fp, 1)
                            tp = np.append(tp, 0)
                # sort by score
                indices = np.argsort(-scores, kind="stable")
                fp = fp[indices]
                tp = tp[indices]
                # compute cumulative false positives and true positives
                fp = np.cumsum(fp)
                tp = np.cumsum(tp)
                # compute recall and precision
                recall = tp / (total_gts+np.finfo(np.float64).eps)
                precision = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
                ap = _compute_ap(recall, precision)
                self.all_ap[_label] = ap
                # print(recall, precision)
        return self.all_ap

    def Mean_Precision(self):
        return float(np.mean(list(self.all_ap.values()))) if self.all_ap else 0.0

    def evaluate(self):
        from .eval_coco import all_gather

        fields = ("gt_labels", "gt_bboxes", "pred_labels", "pred_scores", "pred_bboxes")
        local = tuple(getattr(self, field) for field in fields)
        gathered = all_gather(local)
        for field, values in zip(fields, zip(*gathered)):
            setattr(self, field, [entry for rank_values in values for entry in rank_values])
        try:
            performances = self.Precision()
        finally:
            for field, values in zip(fields, local):
                setattr(self, field, values)
        performances['mAP'] = self.Mean_Precision()
        performances['performance'] = performances['mAP']
        return performances

    def reset(self):
        self.gt_labels = []
        self.gt_bboxes = []
        self.pred_labels = []
        self.pred_scores = []
        self.pred_bboxes = []
        self.count = 0

def xyxy2xywh(bbox):
    """
    change bbox to coco format
    :param bbox: [x1, y1, x2, y2]
    :return: [x, y, w, h]
    """
    return [
        bbox[0],
        bbox[1],
        bbox[2] - bbox[0],
        bbox[3] - bbox[1],
    ]

class COCOEvaluator(BaseEvaluator):
    def __init__(self, dataset, iou_thread=0.5):
        self.dataset = dataset
        self.num_class = dataset.num_classes
        self.dictionary = dataset.dictionary
        self.iou_thread = iou_thread
        self.rsts = {}
        self.count = 0
        assert hasattr(dataset, 'coco_api')
        self.coco_api = dataset.coco_api
        self.cat_ids = dataset.cat_ids
        self.metric_names = ['mAP', 'AP_50', 'AP_75', 'AP_small', 'AP_medium', 'AP_large'
                             ,'Recall_1', 'Recall_10', 'Recall_100', 'Recall_small', 'Recall_medium', 'Recall_large']

    def update(self, gt, preds):
        # self.rsts[gt['img_info']['id'].cpu().numpy()[0]] = preds
        if isinstance(preds, list):
            for i, pred in enumerate(preds):
                self.rsts[gt['img_info']['id'].cpu().numpy()[i]] = pred
                self.count = self.count + 1
        else:
            self.rsts[gt['img_info']['id'].cpu().numpy()[0]] = preds
            self.count = self.count + 1

    def rsts2json(self):
        """
        results: {image_id: {label: [bboxes...] } }
        :return coco json format: {image_id:
                                   category_id:
                                   bbox:
                                   score: }
        """
        json_rsts = []
        for image_id, dets in self.rsts.items():
            if dets is None:
                continue
            for label, bboxes in dets.items():
                category_id = self.cat_ids[label]
                for bbox in bboxes:
                    score = float(bbox[4])
                    detection = dict(
                        image_id=int(image_id),
                        category_id=int(category_id),
                        bbox=xyxy2xywh(bbox),
                        score=score)
                    json_rsts.append(detection)
        return json_rsts

    def CocoEvaluate(self):
        rsts_json = self.rsts2json()
        json_path = 'rst_coco.json'
        json.dump(rsts_json, open(json_path, 'w'))
        coco_dets = self.coco_api.loadRes(json_path)
        coco_eval = COCOeval(copy.deepcopy(self.coco_api), copy.deepcopy(coco_dets), "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        # aps = coco_eval.stats[:6]
        aps = coco_eval.stats
        eval_results = {}
        for k, v in zip(self.metric_names, aps):
            eval_results[k] = v
        return eval_results

    def evaluate(self):
        if self.count < 1:
            return None
        performances = self.CocoEvaluate()
        performances['performance'] = performances['mAP']
        return performances

    def reset(self):
        self.rsts = {}
        self.count = 0
