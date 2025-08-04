#!/usr/bin/env python3
# ------------------------------------------------------------------------------
# SPEED+ Dataset Validation Script
# Checks if the dataset is properly formatted for HRNet training
# ------------------------------------------------------------------------------

import os
import json
import argparse
import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(description='Validate SPEED+ dataset format')
    
    parser.add_argument('--data_dir', type=str, required=True,
                        help='SPEED+ dataset directory')
    parser.add_argument('--split', type=str, default='train',
                        choices=['train', 'val', 'test'],
                        help='Dataset split to check')
    parser.add_argument('--num_samples', type=int, default=5,
                        help='Number of samples to visualize')
    parser.add_argument('--save_vis', action='store_true',
                        help='Save visualization images')
    
    return parser.parse_args()


class SPEEDPlusChecker:
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self.required_files = [
            'train_annotations.json',
            'val_annotations.json', 
            'keypoints_3d_template.json',
            'camera_params.json'
        ]
        self.required_dirs = [
            'images/train',
            'images/val'
        ]
        
        # SPEED+ keypoint names for visualization
        self.keypoint_names = [
            'P0_left_bottom', 'P1_left_top', 'P2_right_top', 'P3_right_bottom',
            'P4_left_high', 'P5_right_high', 'P6_right_back_high', 'P7_left_back_high',
            'P8_front_center', 'P9_left_wing', 'P10_right_wing'
        ]
        
        # Spacecraft structure connections for visualization
        self.connections = [
            # Base rectangle frame
            (0, 1), (1, 2), (2, 3), (3, 0),
            # Height frame  
            (4, 5), (5, 6), (6, 7), (7, 4),
            # Vertical connections
            (0, 7), (1, 4), (2, 5), (3, 6),
            # Wing connections
            (1, 9), (2, 10),
            # Front connections
            (3, 8), (6, 8)
        ]

    def check_directory_structure(self):
        """Check if required files and directories exist"""
        print("🔍 Checking directory structure...")
        
        missing_files = []
        missing_dirs = []
        
        # Check required files
        for file_name in self.required_files:
            file_path = self.data_dir / file_name
            if not file_path.exists():
                missing_files.append(file_name)
            else:
                print(f"✅ Found: {file_name}")
        
        # Check required directories
        for dir_name in self.required_dirs:
            dir_path = self.data_dir / dir_name
            if not dir_path.exists():
                missing_dirs.append(dir_name)
            else:
                print(f"✅ Found: {dir_name}")
        
        if missing_files:
            print(f"❌ Missing files: {missing_files}")
            return False
            
        if missing_dirs:
            print(f"❌ Missing directories: {missing_dirs}")
            return False
            
        print("✅ Directory structure is correct!")
        return True

    def check_annotations_format(self, split):
        """Check annotation file format"""
        print(f"\n🔍 Checking {split} annotations format...")
        
        annotation_file = self.data_dir / f'{split}_annotations.json'
        if not annotation_file.exists():
            print(f"❌ Annotation file not found: {annotation_file}")
            return False, None
        
        try:
            with open(annotation_file, 'r') as f:
                annotations = json.load(f)
        except Exception as e:
            print(f"❌ Error loading annotations: {e}")
            return False, None
        
        if not isinstance(annotations, list):
            print("❌ Annotations should be a list")
            return False, None
        
        print(f"✅ Found {len(annotations)} annotations")
        
        # Check first annotation format
        if len(annotations) > 0:
            ann = annotations[0]
            required_keys = ['filename', 'r_Vo2To_vbs_true', 'q_vbs2tango_true', 'keypoints_2d']
            
            for key in required_keys:
                if key not in ann:
                    print(f"❌ Missing key in annotation: {key}")
                    return False, None
            
            # Check keypoints format
            keypoints = ann['keypoints_2d']
            if len(keypoints) != 11:
                print(f"❌ Expected 11 keypoints, got {len(keypoints)}")
                return False, None
            
            for i, kp in enumerate(keypoints):
                if len(kp) != 3:
                    print(f"❌ Keypoint {i} should have 3 values [x, y, visibility]")
                    return False, None
            
            print("✅ Annotation format is correct!")
        
        return True, annotations

    def check_images_exist(self, annotations, split):
        """Check if all images exist"""
        print(f"\n🔍 Checking if images exist for {split} split...")
        
        image_dir = self.data_dir / 'images' / split
        missing_images = []
        
        for ann in annotations[:100]:  # Check first 100 to save time
            image_path = image_dir / ann['filename']
            if not image_path.exists():
                missing_images.append(ann['filename'])
        
        if missing_images:
            print(f"❌ Missing images (showing first 10): {missing_images[:10]}")
            return False
        else:
            print(f"✅ All checked images exist!")
            return True

    def check_3d_template(self):
        """Check 3D keypoints template"""
        print(f"\n🔍 Checking 3D keypoints template...")
        
        template_file = self.data_dir / 'keypoints_3d_template.json'
        try:
            with open(template_file, 'r') as f:
                template = json.load(f)
            
            keypoints_3d = np.array(template['keypoints_3d'])
            if keypoints_3d.shape != (11, 3):
                print(f"❌ Expected (11, 3) shape, got {keypoints_3d.shape}")
                return False
            
            print("✅ 3D template format is correct!")
            print(f"   Keypoint range: X[{keypoints_3d[:, 0].min():.3f}, {keypoints_3d[:, 0].max():.3f}]")
            print(f"                   Y[{keypoints_3d[:, 1].min():.3f}, {keypoints_3d[:, 1].max():.3f}]")
            print(f"                   Z[{keypoints_3d[:, 2].min():.3f}, {keypoints_3d[:, 2].max():.3f}]")
            return True
            
        except Exception as e:
            print(f"❌ Error checking 3D template: {e}")
            return False

    def check_camera_params(self):
        """Check camera parameters"""
        print(f"\n🔍 Checking camera parameters...")
        
        camera_file = self.data_dir / 'camera_params.json'
        try:
            with open(camera_file, 'r') as f:
                camera_params = json.load(f)
            
            required_keys = ['camera_matrix', 'dist_coeffs', 'image_size']
            for key in required_keys:
                if key not in camera_params:
                    print(f"❌ Missing camera parameter: {key}")
                    return False
            
            camera_matrix = np.array(camera_params['camera_matrix'])
            if camera_matrix.shape != (3, 3):
                print(f"❌ Camera matrix should be (3, 3), got {camera_matrix.shape}")
                return False
            
            dist_coeffs = np.array(camera_params['dist_coeffs'])
            if len(dist_coeffs) != 5:
                print(f"❌ Distortion coefficients should be 5, got {len(dist_coeffs)}")
                return False
            
            print("✅ Camera parameters are correct!")
            print(f"   Focal length: fx={camera_matrix[0,0]:.1f}, fy={camera_matrix[1,1]:.1f}")
            print(f"   Principal point: cx={camera_matrix[0,2]:.1f}, cy={camera_matrix[1,2]:.1f}")
            return True
            
        except Exception as e:
            print(f"❌ Error checking camera parameters: {e}")
            return False

    def visualize_samples(self, annotations, split, num_samples=5, save_vis=False):
        """Visualize some samples"""
        print(f"\n🎨 Visualizing {num_samples} samples from {split} split...")
        
        image_dir = self.data_dir / 'images' / split
        
        # Create output directory if saving
        if save_vis:
            vis_dir = self.data_dir / 'validation_vis'
            vis_dir.mkdir(exist_ok=True)
        
        for i in range(min(num_samples, len(annotations))):
            ann = annotations[i]
            image_path = image_dir / ann['filename']
            
            if not image_path.exists():
                print(f"⚠️  Image not found: {ann['filename']}")
                continue
            
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"⚠️  Could not load image: {ann['filename']}")
                continue
            
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Draw keypoints and connections
            keypoints_2d = np.array(ann['keypoints_2d'])
            
            # Create figure
            fig, ax = plt.subplots(1, 1, figsize=(12, 8))
            ax.imshow(image)
            
            # Draw connections
            for conn in self.connections:
                p1, p2 = conn
                if (keypoints_2d[p1, 2] > 0 and keypoints_2d[p2, 2] > 0):
                    ax.plot([keypoints_2d[p1, 0], keypoints_2d[p2, 0]], 
                           [keypoints_2d[p1, 1], keypoints_2d[p2, 1]], 
                           'b-', linewidth=2, alpha=0.7)
            
            # Draw keypoints
            for j, (x, y, vis) in enumerate(keypoints_2d):
                if vis > 0:
                    ax.plot(x, y, 'ro', markersize=8)
                    ax.text(x + 10, y - 10, f'P{j}', fontsize=8, 
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
            
            ax.set_title(f'Sample {i+1}: {ann["filename"]}')
            ax.axis('off')
            
            if save_vis:
                plt.savefig(vis_dir / f'sample_{i+1}_{ann["filename"]}.png', 
                           dpi=150, bbox_inches='tight')
                print(f"💾 Saved: sample_{i+1}_{ann['filename']}.png")
            else:
                plt.show()
            
            plt.close()

    def check_keypoint_statistics(self, annotations, split):
        """Check keypoint statistics"""
        print(f"\n📊 Analyzing keypoint statistics for {split} split...")
        
        all_keypoints = []
        visible_counts = np.zeros(11)
        
        for ann in annotations:
            keypoints = np.array(ann['keypoints_2d'])
            all_keypoints.append(keypoints)
            visible_counts += (keypoints[:, 2] > 0).astype(int)
        
        all_keypoints = np.array(all_keypoints)
        
        print(f"   Total samples: {len(annotations)}")
        print(f"   Keypoint visibility rates:")
        for i in range(11):
            rate = visible_counts[i] / len(annotations) * 100
            print(f"     P{i} ({self.keypoint_names[i]}): {rate:.1f}%")
        
        # Check for outliers
        visible_keypoints = all_keypoints[all_keypoints[:, :, 2] > 0]
        if len(visible_keypoints) > 0:
            x_coords = visible_keypoints[:, 0]
            y_coords = visible_keypoints[:, 1]
            
            print(f"   Keypoint coordinate ranges:")
            print(f"     X: [{x_coords.min():.1f}, {x_coords.max():.1f}]")
            print(f"     Y: [{y_coords.min():.1f}, {y_coords.max():.1f}]")
            
            # Check for points outside image bounds
            out_of_bounds = np.sum((x_coords < 0) | (x_coords >= 1920) | 
                                 (y_coords < 0) | (y_coords >= 1200))
            if out_of_bounds > 0:
                print(f"⚠️  Found {out_of_bounds} keypoints outside image bounds")
            else:
                print("✅ All visible keypoints are within image bounds")

    def run_full_check(self, split='train', num_samples=5, save_vis=False):
        """Run full dataset validation"""
        print("🚀 Starting SPEED+ dataset validation...\n")
        
        # 1. Check directory structure
        if not self.check_directory_structure():
            return False
        
        # 2. Check annotations
        success, annotations = self.check_annotations_format(split)
        if not success:
            return False
        
        # 3. Check images exist
        if not self.check_images_exist(annotations, split):
            return False
        
        # 4. Check 3D template
        if not self.check_3d_template():
            return False
        
        # 5. Check camera parameters
        if not self.check_camera_params():
            return False
        
        # 6. Analyze keypoint statistics
        self.check_keypoint_statistics(annotations, split)
        
        # 7. Visualize samples
        self.visualize_samples(annotations, split, num_samples, save_vis)
        
        print("\n🎉 Dataset validation completed successfully!")
        print("💡 Your SPEED+ dataset is ready for HRNet training!")
        return True


def main():
    args = parse_args()
    
    checker = SPEEDPlusChecker(args.data_dir)
    success = checker.run_full_check(
        split=args.split,
        num_samples=args.num_samples,
        save_vis=args.save_vis
    )
    
    if not success:
        print("\n❌ Dataset validation failed! Please fix the issues above.")
        exit(1)
    else:
        print(f"\n✅ Dataset validation passed! Ready to train with:")
        print(f"   python tools/train_speedplus.py --data_dir {args.data_dir}")


if __name__ == '__main__':
    main()