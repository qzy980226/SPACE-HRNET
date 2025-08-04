# ------------------------------------------------------------------------------
# Copyright (c) Microsoft
# Licensed under the MIT License.
# Written by Bin Xiao (leoxiaobin@gmail.com)
# Updated to support SPEED+ dataset
# ------------------------------------------------------------------------------

from .COCOKeypoints import CocoKeypoints as coco
from .CrowdPoseKeypoints import CrowdPoseKeypoints as crowd_pose
from .SPEEDPlusKeypoints import SPEEDPlusKeypoints as speedplus
from .build import make_dataloader
from .build import make_test_dataloader

# dataset dependent configuration for visualization
coco_part_labels = [
    'nose', 'eye_l', 'eye_r', 'ear_l', 'ear_r',
    'sho_l', 'sho_r', 'elb_l', 'elb_r', 'wri_l', 'wri_r',
    'hip_l', 'hip_r', 'kne_l', 'kne_r', 'ank_l', 'ank_r'
]
coco_part_idx = {
    b: a for a, b in enumerate(coco_part_labels)
}
coco_part_orders = [
    ('nose', 'eye_l'), ('eye_l', 'eye_r'), ('eye_r', 'nose'),
    ('eye_l', 'ear_l'), ('eye_r', 'ear_r'), ('ear_l', 'sho_l'),
    ('ear_r', 'sho_r'), ('sho_l', 'sho_r'), ('sho_l', 'hip_l'),
    ('sho_r', 'hip_r'), ('hip_l', 'hip_r'), ('sho_l', 'elb_l'),
    ('elb_l', 'wri_l'), ('sho_r', 'elb_r'), ('elb_r', 'wri_r'),
    ('hip_l', 'kne_l'), ('kne_l', 'ank_l'), ('hip_r', 'kne_r'),
    ('kne_r', 'ank_r')
]

crowd_pose_part_labels = [
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle',
    'head', 'neck'
]
crowd_pose_part_idx = {
    b: a for a, b in enumerate(crowd_pose_part_labels)
}
crowd_pose_part_orders = [
    ('head', 'neck'), ('neck', 'left_shoulder'), ('neck', 'right_shoulder'),
    ('left_shoulder', 'right_shoulder'), ('left_shoulder', 'left_hip'),
    ('right_shoulder', 'right_hip'), ('left_hip', 'right_hip'), ('left_shoulder', 'left_elbow'),
    ('left_elbow', 'left_wrist'), ('right_shoulder', 'right_elbow'), ('right_elbow', 'right_wrist'),
    ('left_hip', 'left_knee'), ('left_knee', 'left_ankle'), ('right_hip', 'right_knee'),
    ('right_knee', 'right_ankle')
]

# SPEED+ spacecraft keypoint labels and connections
speedplus_part_labels = [
    'p0_left_bottom', 'p1_left_top', 'p2_right_top', 'p3_right_bottom',
    'p4_left_high', 'p5_right_high', 'p6_right_back_high', 'p7_left_back_high',
    'p8_front_center', 'p9_left_wing', 'p10_right_wing'
]
speedplus_part_idx = {
    b: a for a, b in enumerate(speedplus_part_labels)
}
# SPEED+ keypoint topology based on spacecraft structure
speedplus_part_orders = [
    # Base rectangle frame
    ('p0_left_bottom', 'p1_left_top'), ('p1_left_top', 'p2_right_top'), 
    ('p2_right_top', 'p3_right_bottom'), ('p3_right_bottom', 'p0_left_bottom'),
    # Height frame
    ('p4_left_high', 'p5_right_high'), ('p5_right_high', 'p6_right_back_high'),
    ('p6_right_back_high', 'p7_left_back_high'), ('p7_left_back_high', 'p4_left_high'),
    # Vertical connections
    ('p0_left_bottom', 'p7_left_back_high'), ('p1_left_top', 'p4_left_high'),
    ('p2_right_top', 'p5_right_high'), ('p3_right_bottom', 'p6_right_back_high'),
    # Wing connections
    ('p1_left_top', 'p9_left_wing'), ('p2_right_top', 'p10_right_wing'),
    # Front connections
    ('p3_right_bottom', 'p8_front_center'), ('p6_right_back_high', 'p8_front_center')
]

VIS_CONFIG = {
    'COCO': {
        'part_labels': coco_part_labels,
        'part_idx': coco_part_idx,
        'part_orders': coco_part_orders
    },
    'CROWDPOSE': {
        'part_labels': crowd_pose_part_labels,
        'part_idx': crowd_pose_part_idx,
        'part_orders': crowd_pose_part_orders
    },
    'SPEEDPLUS': {
        'part_labels': speedplus_part_labels,
        'part_idx': speedplus_part_idx,
        'part_orders': speedplus_part_orders
    }
}
