# ------------------------------------------------------------------------------
# SPEED+ Keypoints Dataset for HigherHRNet Training
# Based on Microsoft's HigherHRNet implementation
# ------------------------------------------------------------------------------

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import logging
import numpy as np
from .SPEEDPlusDataset import SPEEDPlusDataset
from .target_generators import HeatmapGenerator

logger = logging.getLogger(__name__)


class SPEEDPlusKeypoints(SPEEDPlusDataset):
    def __init__(self,
                 cfg,
                 dataset_name,
                 remove_images_without_annotations,
                 heatmap_generator,
                 joints_generator,
                 transforms=None):
        super().__init__(cfg.DATASET.ROOT, dataset_name, cfg.DATASET.DATA_FORMAT)

        # SPEED+ has 11 keypoints
        assert cfg.DATASET.NUM_JOINTS == 11, 'Number of joints for SPEED+ should be 11'

        self.num_scales = self._init_check(heatmap_generator, joints_generator)
        
        self.num_joints = cfg.DATASET.NUM_JOINTS
        self.with_center = cfg.DATASET.WITH_CENTER
        self.num_joints_without_center = self.num_joints - 1 \
            if self.with_center else self.num_joints
        self.scale_aware_sigma = cfg.DATASET.SCALE_AWARE_SIGMA
        self.base_sigma = cfg.DATASET.BASE_SIGMA
        self.base_size = cfg.DATASET.BASE_SIZE
        self.int_sigma = cfg.DATASET.INT_SIGMA

        if remove_images_without_annotations:
            # For SPEED+, we assume all images have annotations
            # Filter can be added here if needed
            pass

        self.transforms = transforms
        self.heatmap_generator = heatmap_generator
        self.joints_generator = joints_generator

    def __getitem__(self, idx):
        img, target = super().__getitem__(idx)
        
        # Create mask (no crowd annotations in SPEED+, so all pixels are valid)
        mask = self.get_mask(target, idx)
        
        # Convert target to the format expected by HRNet
        # Create a single "person" annotation with spacecraft keypoints
        anno = [{
            'keypoints': target['keypoints'].flatten(),  # HRNet expects flattened keypoints
            'num_keypoints': self.num_joints,
            'iscrowd': 0,
            'bbox': self._get_bbox_from_keypoints(target['keypoints']),
            'area': self._calculate_area(target['keypoints']),
            'image_id': target['image_id']
        }]

        # Get joints in the format expected by HRNet
        joints = self.get_joints(anno)

        mask_list = [mask.copy() for _ in range(self.num_scales)]
        joints_list = [joints.copy() for _ in range(self.num_scales)]
        target_list = list()

        if self.transforms:
            img, mask_list, joints_list = self.transforms(
                img, mask_list, joints_list
            )

        for scale_id in range(self.num_scales):
            target_t = self.heatmap_generator[scale_id](joints_list[scale_id])
            joints_t = self.joints_generator[scale_id](joints_list[scale_id])

            target_list.append(target_t.astype(np.float32))
            mask_list[scale_id] = mask_list[scale_id].astype(np.float32)
            joints_list[scale_id] = joints_t.astype(np.int32)

        return img, target_list, mask_list, joints_list

    def get_joints(self, anno):
        num_people = len(anno)

        if self.scale_aware_sigma:
            joints = np.zeros((num_people, self.num_joints, 4))
        else:
            joints = np.zeros((num_people, self.num_joints, 3))

        for i, obj in enumerate(anno):
            # Reshape keypoints from flattened format
            keypoints_flat = np.array(obj['keypoints']).reshape([-1, 3])
            joints[i, :self.num_joints_without_center, :3] = keypoints_flat
            
            if self.with_center:
                # Calculate center as mean of visible keypoints
                visible_keypoints = keypoints_flat[keypoints_flat[:, 2] > 0]
                if len(visible_keypoints) > 0:
                    center = np.mean(visible_keypoints[:, :2], axis=0)
                    joints[i, -1, :2] = center
                    joints[i, -1, 2] = 1
                    
            if self.scale_aware_sigma:
                # Calculate sigma based on spacecraft size
                box = obj['bbox']
                size = max(box[2], box[3])
                sigma = size / self.base_size * self.base_sigma
                if self.int_sigma:
                    sigma = int(np.round(sigma + 0.5))
                assert sigma > 0, sigma
                joints[i, :, 3] = sigma

        return joints

    def get_mask(self, target, idx):
        # For SPEED+, we don't have crowd annotations
        # Create a mask that allows all pixels
        # In a real scenario, you might want to mask out background
        h, w = 1200, 1920  # SPEED+ image dimensions
        m = np.zeros((h, w))
        return m < 0.5  # All True (all pixels valid)

    def _get_bbox_from_keypoints(self, keypoints):
        """Calculate bounding box from keypoints"""
        visible_keypoints = keypoints[keypoints[:, 2] > 0]
        if len(visible_keypoints) == 0:
            return [0, 0, 100, 100]  # Default bbox
        
        x_coords = visible_keypoints[:, 0]
        y_coords = visible_keypoints[:, 1]
        
        x_min, x_max = np.min(x_coords), np.max(x_coords)
        y_min, y_max = np.min(y_coords), np.max(y_coords)
        
        # Add some padding
        padding = 50
        width = x_max - x_min + 2 * padding
        height = y_max - y_min + 2 * padding
        
        return [x_min - padding, y_min - padding, width, height]

    def _calculate_area(self, keypoints):
        """Calculate area of the keypoints bounding box"""
        bbox = self._get_bbox_from_keypoints(keypoints)
        return bbox[2] * bbox[3]

    def _init_check(self, heatmap_generator, joints_generator):
        assert isinstance(heatmap_generator, (list, tuple)), 'heatmap_generator should be a list or tuple'
        assert isinstance(joints_generator, (list, tuple)), 'joints_generator should be a list or tuple'
        assert len(heatmap_generator) == len(joints_generator), \
            'heatmap_generator and joints_generator should have same length,'\
            'got {} vs {}.'.format(
                len(heatmap_generator), len(joints_generator)
            )
        return len(heatmap_generator)

    def processKeypoints(self, keypoints):
        """Process keypoints for evaluation"""
        tmp = keypoints.copy()
        if keypoints[:, 2].max() > 0:
            p = keypoints[keypoints[:, 2] > 0][:, :2].mean(axis=0)
            num_keypoints = keypoints.shape[0]
            for i in range(num_keypoints):
                tmp[i][0:3] = [
                    float(keypoints[i][0]),
                    float(keypoints[i][1]),
                    float(keypoints[i][2])
                ]
        return tmp