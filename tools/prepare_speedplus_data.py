#!/usr/bin/env python3
# ------------------------------------------------------------------------------
# SPEED+ Data Preparation Script
# Converts SPEED+ dataset format to HRNet training format
# ------------------------------------------------------------------------------

import os
import json
import argparse
import pandas as pd
import numpy as np
import cv2
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description='Prepare SPEED+ dataset for HRNet training')
    
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Input directory containing SPEED+ raw data')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for processed data')
    parser.add_argument('--split_ratio', type=float, default=0.8,
                        help='Train/val split ratio (default: 0.8)')
    parser.add_argument('--keypoints_template', type=str,
                        help='Path to 3D keypoints template Excel file')
    
    return parser.parse_args()


class SPEEDPlusDataProcessor:
    def __init__(self, input_dir, output_dir, keypoints_template=None):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        
        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / 'images' / 'train').mkdir(parents=True, exist_ok=True)
        (self.output_dir / 'images' / 'val').mkdir(parents=True, exist_ok=True)
        (self.output_dir / 'images' / 'test').mkdir(parents=True, exist_ok=True)
        
        # Load 3D keypoints template
        if keypoints_template and os.path.exists(keypoints_template):
            self.keypoints_3d = self._load_keypoints_template(keypoints_template)
        else:
            print("Warning: Using hardcoded 3D keypoints template")
            self.keypoints_3d = self._get_hardcoded_keypoints()
        
        # Camera parameters for SPEED+
        self.camera_matrix = np.array([
            [2988.58, 0, 960],
            [0, 2988.34, 600],
            [0, 0, 1]
        ], dtype=np.float32)
        
        self.dist_coeffs = np.array([-0.2238, 0.5141, -0.0007, -0.0002, -0.1312], dtype=np.float32)

    def _load_keypoints_template(self, template_path):
        """Load 3D keypoints from Excel template"""
        try:
            df = pd.read_excel(template_path)
            keypoints_3d = np.array([
                df['X'].values,
                df['Y'].values, 
                df['Z'].values
            ]).T  # Shape: (11, 3)
            return keypoints_3d.astype(np.float32)
        except Exception as e:
            print(f"Error loading template: {e}")
            return self._get_hardcoded_keypoints()

    def _get_hardcoded_keypoints(self):
        """Hardcoded 3D keypoint coordinates"""
        return np.array([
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

    def _quaternion_to_rotation_matrix(self, q):
        """Convert quaternion to rotation matrix"""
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

    def _process_pose_annotations(self, pose_file):
        """Process pose annotations from JSON file"""
        with open(pose_file, 'r') as f:
            pose_data = json.load(f)
        
        annotations = []
        for entry in pose_data:
            filename = entry['filename']
            
            # Get pose information
            r_vec = np.array(entry['r_Vo2To_vbs_true'], dtype=np.float32)
            q_vec = np.array(entry['q_vbs2tango_true'], dtype=np.float32)  # [qx, qy, qz, qw]
            
            # Transform 3D keypoints
            R = self._quaternion_to_rotation_matrix(q_vec)
            points_3d_transformed = (R @ self.keypoints_3d.T).T + r_vec
            
            # Convert rotation matrix to rotation vector for projection
            rvec, _ = cv2.Rodrigues(R)
            tvec = r_vec.reshape(3, 1)
            
            # Project to 2D
            keypoints_2d = self._project_3d_to_2d(points_3d_transformed, rvec, tvec)
            
            # Check if keypoints are within image bounds
            valid_keypoints = []
            for kp in keypoints_2d:
                x, y = kp
                if 0 <= x < 1920 and 0 <= y < 1200:  # SPEED+ image dimensions
                    valid_keypoints.append([x, y, 1.0])  # [x, y, visibility]
                else:
                    valid_keypoints.append([x, y, 0.0])  # Out of bounds
            
            annotation = {
                'filename': filename,
                'r_Vo2To_vbs_true': r_vec.tolist(),
                'q_vbs2tango_true': q_vec.tolist(),
                'keypoints_2d': valid_keypoints,
                'keypoints_3d': points_3d_transformed.tolist(),
                'pose_3d': points_3d_transformed.tolist()  # Alias for compatibility
            }
            annotations.append(annotation)
        
        return annotations

    def _copy_images(self, annotations, split, image_source_dir):
        """Copy images to appropriate split directory"""
        split_dir = self.output_dir / 'images' / split
        
        copied_files = []
        for ann in annotations:
            filename = ann['filename']
            src_path = image_source_dir / filename
            dst_path = split_dir / filename
            
            if src_path.exists():
                # Copy image
                import shutil
                shutil.copy2(src_path, dst_path)
                copied_files.append(filename)
            else:
                print(f"Warning: Image not found: {src_path}")
        
        print(f"Copied {len(copied_files)} images to {split} split")
        return copied_files

    def process_dataset(self, split_ratio=0.8):
        """Process the entire SPEED+ dataset"""
        # Find pose annotation files
        pose_files = list(self.input_dir.glob('**/pose_*.json'))
        if not pose_files:
            # Try alternative naming
            pose_files = list(self.input_dir.glob('**/*.json'))
            pose_files = [f for f in pose_files if 'pose' in f.name.lower()]
        
        if not pose_files:
            raise FileNotFoundError("No pose annotation files found in input directory")
        
        print(f"Found {len(pose_files)} pose annotation files")
        
        all_annotations = []
        for pose_file in pose_files:
            print(f"Processing: {pose_file}")
            annotations = self._process_pose_annotations(pose_file)
            all_annotations.extend(annotations)
        
        print(f"Total annotations: {len(all_annotations)}")
        
        # Split data
        np.random.seed(42)  # For reproducible splits
        np.random.shuffle(all_annotations)
        
        split_idx = int(len(all_annotations) * split_ratio)
        train_annotations = all_annotations[:split_idx]
        val_annotations = all_annotations[split_idx:]
        
        print(f"Train: {len(train_annotations)}, Val: {len(val_annotations)}")
        
        # Find image directory
        image_dirs = list(self.input_dir.glob('**/images'))
        if not image_dirs:
            image_dirs = [self.input_dir]  # Assume images are in root
        
        image_source_dir = image_dirs[0]
        print(f"Using image directory: {image_source_dir}")
        
        # Copy images and save annotations
        self._copy_images(train_annotations, 'train', image_source_dir)
        self._copy_images(val_annotations, 'val', image_source_dir)
        
        # Save annotation files
        with open(self.output_dir / 'train_annotations.json', 'w') as f:
            json.dump(train_annotations, f, indent=2)
        
        with open(self.output_dir / 'val_annotations.json', 'w') as f:
            json.dump(val_annotations, f, indent=2)
        
        # Save 3D keypoints template
        template_data = {
            'keypoints_3d': self.keypoints_3d.tolist(),
            'labels': [
                'p0_left_bottom', 'p1_left_top', 'p2_right_top', 'p3_right_bottom',
                'p4_left_high', 'p5_right_high', 'p6_right_back_high', 'p7_left_back_high',
                'p8_front_center', 'p9_left_wing', 'p10_right_wing'
            ]
        }
        
        with open(self.output_dir / 'keypoints_3d_template.json', 'w') as f:
            json.dump(template_data, f, indent=2)
        
        # Save camera parameters
        camera_params = {
            'camera_matrix': self.camera_matrix.tolist(),
            'dist_coeffs': self.dist_coeffs.tolist(),
            'image_size': [1920, 1200]
        }
        
        with open(self.output_dir / 'camera_params.json', 'w') as f:
            json.dump(camera_params, f, indent=2)
        
        print("Dataset processing completed!")
        print(f"Output directory: {self.output_dir}")
        print("Files created:")
        print("  - train_annotations.json")
        print("  - val_annotations.json") 
        print("  - keypoints_3d_template.json")
        print("  - camera_params.json")
        print("  - images/train/")
        print("  - images/val/")


def main():
    args = parse_args()
    
    processor = SPEEDPlusDataProcessor(
        args.input_dir,
        args.output_dir,
        args.keypoints_template
    )
    
    processor.process_dataset(args.split_ratio)


if __name__ == '__main__':
    main()