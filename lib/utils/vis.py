# ------------------------------------------------------------------------------
# Copyright (c) Microsoft
# Licensed under the MIT License.
# Written by Bin Xiao (leoxiaobin@gmail.com)
# Modified by Bowen Cheng (bcheng9@illinois.edu)
# Updated to support SPEED+ spacecraft visualization
# ------------------------------------------------------------------------------

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math

import cv2
import numpy as np
import torchvision

from dataset import VIS_CONFIG


def add_joints(image, joints, color, dataset='COCO'):
    part_idx = VIS_CONFIG[dataset]['part_idx']
    part_orders = VIS_CONFIG[dataset]['part_orders']

    def link(a, b, color):
        if part_idx[a] < joints.shape[0] and part_idx[b] < joints.shape[0]:
            jointa = joints[part_idx[a]]
            jointb = joints[part_idx[b]]
            if jointa[2] > 0 and jointb[2] > 0:
                cv2.line(
                    image,
                    (int(jointa[0]), int(jointa[1])),
                    (int(jointb[0]), int(jointb[1])),
                    color,
                    2
                )

    # add joints
    for joint in joints:
        if joint[2] > 0:
            # Different point sizes for different datasets
            point_size = 3 if dataset == 'SPEEDPLUS' else 1
            cv2.circle(image, (int(joint[0]), int(joint[1])), point_size, color, 2)

    # add links
    for pair in part_orders:
        link(pair[0], pair[1], color)

    return image


def add_joints_with_labels(image, joints, color, dataset='SPEEDPLUS'):
    """Add joints with labels for better visualization of spacecraft keypoints"""
    part_labels = VIS_CONFIG[dataset]['part_labels']
    part_idx = VIS_CONFIG[dataset]['part_idx']
    part_orders = VIS_CONFIG[dataset]['part_orders']

    def link(a, b, color):
        if part_idx[a] < joints.shape[0] and part_idx[b] < joints.shape[0]:
            jointa = joints[part_idx[a]]
            jointb = joints[part_idx[b]]
            if jointa[2] > 0 and jointb[2] > 0:
                cv2.line(
                    image,
                    (int(jointa[0]), int(jointa[1])),
                    (int(jointb[0]), int(jointb[1])),
                    color,
                    3  # Thicker lines for spacecraft
                )

    # add joints with labels
    for i, joint in enumerate(joints):
        if joint[2] > 0:
            # Draw joint point
            cv2.circle(image, (int(joint[0]), int(joint[1])), 5, color, -1)
            
            # Add label
            if i < len(part_labels):
                label = f"P{i}"  # Simplified label
                cv2.putText(image, label, 
                           (int(joint[0]) + 10, int(joint[1]) - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # add structure links
    for pair in part_orders:
        link(pair[0], pair[1], color)

    return image


def save_valid_image(image, joints, file_name, dataset='COCO'):
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    if dataset == 'SPEEDPLUS':
        # For spacecraft, we usually have only one "person" (spacecraft)
        if len(joints) > 0:
            # Use a distinctive color for spacecraft
            color = [0, 255, 255]  # Yellow for spacecraft
            add_joints_with_labels(image, joints[0], color, dataset)
    else:
        # Original behavior for human pose datasets
        for person in joints:
            color = np.random.randint(0, 255, size=3)
            color = [int(i) for i in color]
            add_joints(image, person, color, dataset=dataset)

    cv2.imwrite(file_name, image)


def save_spacecraft_detailed_image(image, joints, pose_3d, file_name):
    """Save a detailed visualization for spacecraft with 3D pose information"""
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    if len(joints) > 0:
        spacecraft = joints[0]
        
        # Draw spacecraft structure with different colors for different parts
        colors = {
            'base_frame': [0, 255, 0],      # Green for base frame
            'height_frame': [255, 0, 0],    # Blue for height frame  
            'vertical_conn': [0, 0, 255],   # Red for vertical connections
            'wings': [255, 255, 0],         # Cyan for wings
            'front': [255, 0, 255]          # Magenta for front
        }
        
        # Draw base rectangle frame (P0-P1-P2-P3-P0)
        base_pairs = [('p0_left_bottom', 'p1_left_top'), ('p1_left_top', 'p2_right_top'), 
                      ('p2_right_top', 'p3_right_bottom'), ('p3_right_bottom', 'p0_left_bottom')]
        
        # Draw height frame (P4-P5-P6-P7-P4)  
        height_pairs = [('p4_left_high', 'p5_right_high'), ('p5_right_high', 'p6_right_back_high'),
                        ('p6_right_back_high', 'p7_left_back_high'), ('p7_left_back_high', 'p4_left_high')]
        
        # Draw vertical connections
        vertical_pairs = [('p0_left_bottom', 'p7_left_back_high'), ('p1_left_top', 'p4_left_high'),
                          ('p2_right_top', 'p5_right_high'), ('p3_right_bottom', 'p6_right_back_high')]
        
        # Draw wing connections
        wing_pairs = [('p1_left_top', 'p9_left_wing'), ('p2_right_top', 'p10_right_wing')]
        
        # Draw front connections
        front_pairs = [('p3_right_bottom', 'p8_front_center'), ('p6_right_back_high', 'p8_front_center')]
        
        def draw_pairs(pairs, color):
            part_idx = VIS_CONFIG['SPEEDPLUS']['part_idx']
            for pair in pairs:
                a, b = pair
                if part_idx[a] < spacecraft.shape[0] and part_idx[b] < spacecraft.shape[0]:
                    jointa = spacecraft[part_idx[a]]
                    jointb = spacecraft[part_idx[b]]
                    if jointa[2] > 0 and jointb[2] > 0:
                        cv2.line(image, (int(jointa[0]), int(jointa[1])),
                                (int(jointb[0]), int(jointb[1])), color, 2)
        
        # Draw different parts with different colors
        draw_pairs(base_pairs, colors['base_frame'])
        draw_pairs(height_pairs, colors['height_frame'])
        draw_pairs(vertical_pairs, colors['vertical_conn'])
        draw_pairs(wing_pairs, colors['wings'])
        draw_pairs(front_pairs, colors['front'])
        
        # Draw keypoints with labels
        part_labels = VIS_CONFIG['SPEEDPLUS']['part_labels']
        for i, joint in enumerate(spacecraft):
            if joint[2] > 0:
                # Draw joint point
                cv2.circle(image, (int(joint[0]), int(joint[1])), 6, [255, 255, 255], -1)
                cv2.circle(image, (int(joint[0]), int(joint[1])), 4, [0, 0, 0], -1)
                
                # Add label
                if i < len(part_labels):
                    label = f"P{i}"
                    cv2.putText(image, label, 
                               (int(joint[0]) + 15, int(joint[1]) - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, [255, 255, 255], 2)
                    cv2.putText(image, label, 
                               (int(joint[0]) + 15, int(joint[1]) - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, [0, 0, 0], 1)
        
        # Add 3D pose information as text overlay
        if pose_3d is not None:
            y_offset = 30
            cv2.putText(image, "3D Pose Information:", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, [255, 255, 255], 2)
            cv2.putText(image, "3D Pose Information:", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 0, 0], 1)
            
            for i, point_3d in enumerate(pose_3d[:5]):  # Show first 5 points
                y_offset += 25
                text = f"P{i}: ({point_3d[0]:.3f}, {point_3d[1]:.3f}, {point_3d[2]:.3f})"
                cv2.putText(image, text, (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, [255, 255, 255], 2)
                cv2.putText(image, text, (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, [0, 0, 0], 1)
    
    cv2.imwrite(file_name, image)


def make_heatmaps(image, heatmaps):
    heatmaps = heatmaps.mul(255)\
                       .clamp(0, 255)\
                       .byte()\
                       .cpu().numpy()

    num_joints, height, width = heatmaps.shape
    image_resized = cv2.resize(image, (int(width), int(height)))

    image_grid = np.zeros((height, (num_joints+1)*width, 3), dtype=np.uint8)

    for j in range(num_joints):
        heatmap = heatmaps[j, :, :]
        colored_heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        image_fused = colored_heatmap*0.7 + image_resized*0.3

        width_begin = width * (j+1)
        width_end = width * (j+2)
        image_grid[:, width_begin:width_end, :] = image_fused

    image_grid[:, 0:width, :] = image_resized

    return image_grid


def make_tagmaps(image, tagmaps):
    num_joints, height, width = tagmaps.shape
    image_resized = cv2.resize(image, (int(width), int(height)))

    image_grid = np.zeros((height, (num_joints+1)*width, 3), dtype=np.uint8)

    for j in range(num_joints):
        tagmap = tagmaps[j, :, :]
        min = float(tagmap.min())
        max = float(tagmap.max())
        tagmap = tagmap.add(-min)\
                       .div(max - min + 1e-5)\
                       .mul(255)\
                       .clamp(0, 255)\
                       .byte()\
                       .cpu()\
                       .numpy()

        colored_tagmap = cv2.applyColorMap(tagmap, cv2.COLORMAP_JET)
        image_fused = colored_tagmap*0.9 + image_resized*0.1

        width_begin = width * (j+1)
        width_end = width * (j+2)
        image_grid[:, width_begin:width_end, :] = image_fused

    image_grid[:, 0:width, :] = image_resized

    return image_grid


def save_batch_image_with_joints(batch_image, batch_joints, batch_joints_vis,
                                 file_name, nrow=8, padding=2):
    '''
    batch_image: [batch_size, channel, height, width]
    batch_joints: [batch_size, num_joints, 3],
    batch_joints_vis: [batch_size, num_joints, 1],
    }
    '''
    grid = torchvision.utils.make_grid(batch_image, nrow, padding, True)
    ndarr = grid.mul(255).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
    ndarr = cv2.cvtColor(ndarr, cv2.COLOR_RGB2BGR)

    nmaps = batch_image.size(0)
    xmaps = min(nrow, nmaps)
    ymaps = int(math.ceil(float(nmaps) / xmaps))
    height = int(batch_image.size(2) + padding)
    width = int(batch_image.size(3) + padding)
    k = 0
    for y in range(ymaps):
        for x in range(xmaps):
            if k >= nmaps:
                break
            joints = batch_joints[k]
            joints_vis = batch_joints_vis[k]

            for joint, joint_vis in zip(joints, joints_vis):
                joint[0] = x * width + padding + joint[0]
                joint[1] = y * height + padding + joint[1]
                if joint_vis[0]:
                    cv2.circle(
                        ndarr,
                        (int(joint[0]), int(joint[1])),
                        2,
                        [255, 0, 0],
                        2
                    )
            k = k + 1
    cv2.imwrite(file_name, ndarr)


def save_batch_maps(
        batch_image,
        batch_maps,
        batch_mask,
        file_name,
        map_type='heatmap',
        normalize=True
):
    if normalize:
        batch_image = batch_image.clone()
        min = float(batch_image.min())
        max = float(batch_image.max())

        batch_image.add_(-min).div_(max - min + 1e-5)

    batch_size = batch_maps.size(0)
    num_joints = batch_maps.size(1)
    map_height = batch_maps.size(2)
    map_width = batch_maps.size(3)

    grid_image = np.zeros(
        (batch_size*map_height, (num_joints+1)*map_width, 3),
        dtype=np.uint8
    )

    for i in range(batch_size):
        image = batch_image[i].mul(255)\
                              .clamp(0, 255)\
                              .byte()\
                              .permute(1, 2, 0)\
                              .cpu().numpy()

        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        maps = batch_maps[i]

        if map_type == 'heatmap':
            image_with_hms = make_heatmaps(image, maps)
        elif map_type == 'tagmap':
            image_with_hms = make_tagmaps(image, maps)

        height_begin = map_height * i
        height_end = map_height * (i + 1)

        grid_image[height_begin:height_end, :, :] = image_with_hms
        if batch_mask is not None:
            mask = np.expand_dims(batch_mask[i].byte().cpu().numpy(), -1)
            grid_image[height_begin:height_end, :map_width, :] = \
                grid_image[height_begin:height_end, :map_width, :] * mask

    cv2.imwrite(file_name, grid_image)


def save_debug_images(
    config,
    batch_images,
    batch_heatmaps,
    batch_masks,
    batch_outputs,
    prefix
):
    if not config.DEBUG.DEBUG:
        return

    num_joints = config.DATASET.NUM_JOINTS
    batch_pred_heatmaps = batch_outputs[:, :num_joints, :, :]
    batch_pred_tagmaps = batch_outputs[:, num_joints:, :, :]

    if config.DEBUG.SAVE_HEATMAPS_GT and batch_heatmaps is not None:
        file_name = '{}_hm_gt.jpg'.format(prefix)
        save_batch_maps(
            batch_images, batch_heatmaps, batch_masks, file_name, 'heatmap'
        )
    if config.DEBUG.SAVE_HEATMAPS_PRED:
        file_name = '{}_hm_pred.jpg'.format(prefix)
        save_batch_maps(
            batch_images, batch_pred_heatmaps, batch_masks, file_name, 'heatmap'
        )
    if config.DEBUG.SAVE_TAGMAPS_PRED:
        file_name = '{}_tag_pred.jpg'.format(prefix)
        save_batch_maps(
            batch_images, batch_pred_tagmaps, batch_masks, file_name, 'tagmap'
        )