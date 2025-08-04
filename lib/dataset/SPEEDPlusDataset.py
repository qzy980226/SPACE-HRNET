# ------------------------------------------------------------------------------
# SPEED+ Dataset Implementation for Spacecraft Keypoint Detection
# Based on Microsoft's HigherHRNet implementation
# ------------------------------------------------------------------------------

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from collections import defaultdict
from collections import OrderedDict
import logging
import os
import os.path
import json
import pandas as pd

import cv2
import numpy as np
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class SPEEDPlusDataset(Dataset):
    """`SPEED+ Dataset for Spacecraft Pose Estimation`

    Args:
        root (string): Root directory where dataset is located.
        dataset (string): Dataset split (train, val, test).
        data_format(string): Data format for reading('jpg', 'png')
        transform (callable, optional): A function/transform that takes in an opencv image
            and returns a transformed version.
        target_transform (callable, optional): A function/transform that takes in the
            target and transforms it.
    """

    def __init__(self, root, dataset, data_format='jpg', transform=None, target_transform=None):
        self.name = 'SPEEDPLUS'
        self.root = root
        self.dataset = dataset
        self.data_format = data_format
        self.transform = transform
        self.target_transform = target_transform
        
        # Load annotations
        self.annotations = self._load_annotations()
        self.ids = list(range(len(self.annotations)))
        
        # SPEED+ has 11 keypoints
        self.num_joints = 11
        
        # Load 3D keypoint template
        self.keypoints_3d_template = self._load_3d_template()
        
        # Camera parameters
        self.camera_matrix = np.array([
            [2988.58, 0, 960],
            [0, 2988.34, 600],
            [0, 0, 1]
        ], dtype=np.float32)
        
        self.dist_coeffs = np.array([-0.2238, 0.5141, -0.0007, -0.0002, -0.1312], dtype=np.float32)
        
        logger.info('=> SPEED+ dataset loaded: {} samples'.format(len(self.annotations)))

    def _load_annotations(self):
        """Load pose annotations from JSON file"""
        json_file = os.path.join(self.root, f'{self.dataset}_annotations.json')
        if not os.path.exists(json_file):
            raise FileNotFoundError(f"Annotation file not found: {json_file}")
        
        with open(json_file, 'r') as f:
            annotations = json.load(f)
        
        return annotations

    def _load_3d_template(self):
        """Load 3D keypoint template from Excel file"""
        excel_file = os.path.join(self.root, 'keypoints_3d_template.xlsx')
        if not os.path.exists(excel_file):
            # Fallback to hardcoded coordinates if Excel file not found
            logger.warning(f"3D template file not found: {excel_file}, using hardcoded coordinates")
            return self._get_hardcoded_3d_template()
        
        try:
            df = pd.read_excel(excel_file)
            keypoints_3d = np.array([
                df['X'].values,
                df['Y'].values, 
                df['Z'].values
            ]).T  # Shape: (11, 3)
            return keypoints_3d.astype(np.float32)
        except Exception as e:
            logger.warning(f"Failed to load 3D template from Excel: {e}, using hardcoded coordinates")
            return self._get_hardcoded_3d_template()

    def _get_hardcoded_3d_template(self):
        """Hardcoded 3D keypoint coordinates from SPEED+ documentation"""
        keypoints_3d = np.array([
            [-0.37, -0.265, 0.02],   # P0
            [-0.37, 0.305, 0.02],    # P1
            [0.37, 0.305, 0.02],     # P2
            [0.37, -0.265, 0.02],    # P3
            [-0.37, 0.385, 0.32],    # P4
            [0.37, 0.385, 0.32],     # P5
            [0.37, -0.385, 0.32],    # P6
            [-0.37, -0.385, 0.3],    # P7
            [0.3, -0.585, 0.247],    # P8
            [-0.54, 0.485, 0.247],   # P9
            [0.55, 0.495, 0.247]     # P10
        ], dtype=np.float32)
        return keypoints_3d

    def _quaternion_to_rotation_matrix(self, q):
        """Convert quaternion to rotation matrix
        q: [qx, qy, qz, qw]
        """
        qx, qy, qz, qw = q
        
        # Normalize quaternion
        norm = np.sqrt(qx**2 + qy**2 + qz**2 + qw**2)
        qx, qy, qz, qw = qx/norm, qy/norm, qz/norm, qw/norm
        
        # Rotation matrix
        R = np.array([
            [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw)],
            [2*(qx*qy + qz*qw), 1 - 2*(qx**2 + qz**2), 2*(qy*qz - qx*qw)],
            [2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1 - 2*(qx**2 + qy**2)]
        ], dtype=np.float32)
        
        return R

    def _project_3d_to_2d(self, points_3d, rvec, tvec):
        """Project 3D points to 2D image coordinates"""
        points_2d, _ = cv2.projectPoints(
            points_3d.reshape(-1, 1, 3),
            rvec,
            tvec,
            self.camera_matrix,
            self.dist_coeffs
        )
        return points_2d.reshape(-1, 2)

    def _get_image_path(self, filename):
        """Get full image path"""
        images_dir = os.path.join(self.root, 'images', self.dataset)
        return os.path.join(images_dir, filename)

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: Tuple (image, target). 
        """
        annotation = self.annotations[index]
        filename = annotation['filename']
        
        # Load image
        img_path = self._get_image_path(filename)
        img = cv2.imread(img_path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Get pose information
        r_vec = np.array(annotation['r_Vo2To_vbs_true'], dtype=np.float32)
        q_vec = np.array(annotation['q_vbs2tango_true'], dtype=np.float32)  # [qx, qy, qz, qw]
        
        # Transform 3D keypoints
        R = self._quaternion_to_rotation_matrix(q_vec)
        points_3d_transformed = (R @ self.keypoints_3d_template.T).T + r_vec
        
        # Convert rotation matrix to rotation vector for projection
        rvec, _ = cv2.Rodrigues(R)
        tvec = r_vec.reshape(3, 1)
        
        # Project to 2D
        keypoints_2d = self._project_3d_to_2d(points_3d_transformed, rvec, tvec)
        
        # Create target format compatible with HRNet
        # Each keypoint: [x, y, visibility]
        keypoints = np.zeros((self.num_joints, 3), dtype=np.float32)
        keypoints[:, :2] = keypoints_2d
        keypoints[:, 2] = 1.0  # All keypoints are visible
        
        target = {
            'keypoints': keypoints,
            'filename': filename,
            'image_id': index,
            'pose_3d': points_3d_transformed,
            'pose_2d': keypoints_2d
        }
        
        if self.transform is not None:
            img = self.transform(img)
        
        if self.target_transform is not None:
            target = self.target_transform(target)
        
        return img, target

    def __len__(self):
        return len(self.annotations)

    def __repr__(self):
        fmt_str = 'Dataset ' + self.__class__.__name__ + '\n'
        fmt_str += '    Number of datapoints: {}\n'.format(self.__len__())
        fmt_str += '    Root Location: {}\n'.format(self.root)
        tmp = '    Transforms (if any): '
        fmt_str += '{0}{1}\n'.format(tmp, self.transform.__repr__().replace('\n', '\n' + ' ' * len(tmp)))
        tmp = '    Target Transforms (if any): '
        fmt_str += '{0}{1}'.format(tmp, self.target_transform.__repr__().replace('\n', '\n' + ' ' * len(tmp)))
        return fmt_str

    def evaluate(self, cfg, preds, scores, output_dir, *args, **kwargs):
        """
        Perform evaluation on SPEED+ dataset
        
        Args:
            cfg: Configuration
            preds: Predictions
            scores: Confidence scores
            output_dir: Output directory
        
        Returns:
            Evaluation results
        """
        # Implement evaluation metrics specific to spacecraft pose estimation
        # This could include keypoint accuracy, pose accuracy, etc.
        
        results = {}
        
        # Calculate PCK (Percentage of Correct Keypoints) metrics
        pck_results = self._calculate_pck(preds, threshold=0.1)
        results.update(pck_results)
        
        # Calculate mean keypoint error
        mke_results = self._calculate_mean_keypoint_error(preds)
        results.update(mke_results)
        
        return results, results.get('PCK@0.1', 0.0)

    def _calculate_pck(self, preds, threshold=0.1):
        """Calculate Percentage of Correct Keypoints"""
        if len(preds) == 0:
            return {'PCK@0.1': 0.0}
        
        correct_keypoints = 0
        total_keypoints = 0
        
        for i, pred in enumerate(preds):
            if i >= len(self.annotations):
                break
                
            # Get ground truth
            annotation = self.annotations[i]
            r_vec = np.array(annotation['r_Vo2To_vbs_true'], dtype=np.float32)
            q_vec = np.array(annotation['q_vbs2tango_true'], dtype=np.float32)
            
            R = self._quaternion_to_rotation_matrix(q_vec)
            points_3d_transformed = (R @ self.keypoints_3d_template.T).T + r_vec
            rvec, _ = cv2.Rodrigues(R)
            tvec = r_vec.reshape(3, 1)
            gt_keypoints_2d = self._project_3d_to_2d(points_3d_transformed, rvec, tvec)
            
            # Calculate errors
            for person_pred in pred:
                if len(person_pred) >= self.num_joints:
                    errors = np.linalg.norm(person_pred[:self.num_joints, :2] - gt_keypoints_2d, axis=1)
                    # Normalize by image diagonal
                    img_diagonal = np.sqrt(1920**2 + 1200**2)
                    normalized_errors = errors / img_diagonal
                    
                    correct_keypoints += np.sum(normalized_errors < threshold)
                    total_keypoints += self.num_joints
                    break  # Only evaluate the first (best) detection
        
        pck = correct_keypoints / total_keypoints if total_keypoints > 0 else 0.0
        return {f'PCK@{threshold}': pck}

    def _calculate_mean_keypoint_error(self, preds):
        """Calculate mean keypoint error in pixels"""
        if len(preds) == 0:
            return {'MKE': float('inf')}
        
        total_error = 0.0
        total_keypoints = 0
        
        for i, pred in enumerate(preds):
            if i >= len(self.annotations):
                break
                
            # Get ground truth (similar to PCK calculation)
            annotation = self.annotations[i]
            r_vec = np.array(annotation['r_Vo2To_vbs_true'], dtype=np.float32)
            q_vec = np.array(annotation['q_vbs2tango_true'], dtype=np.float32)
            
            R = self._quaternion_to_rotation_matrix(q_vec)
            points_3d_transformed = (R @ self.keypoints_3d_template.T).T + r_vec
            rvec, _ = cv2.Rodrigues(R)
            tvec = r_vec.reshape(3, 1)
            gt_keypoints_2d = self._project_3d_to_2d(points_3d_transformed, rvec, tvec)
            
            for person_pred in pred:
                if len(person_pred) >= self.num_joints:
                    errors = np.linalg.norm(person_pred[:self.num_joints, :2] - gt_keypoints_2d, axis=1)
                    total_error += np.sum(errors)
                    total_keypoints += self.num_joints
                    break
        
        mke = total_error / total_keypoints if total_keypoints > 0 else float('inf')
        return {'MKE': mke}