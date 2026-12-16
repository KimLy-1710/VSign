"""Bố cục vector keypoints — một chỗ duy nhất cho mọi kích thước và chỉ số, dùng chung cho keypoints.py (trích),
features.py (tiền xử lý) và segment.py (cắt ký hiệu). Không phụ thuộc thư viện nào, nên các module chỉ cần numpy
(features, segment) không phải kéo theo MediaPipe/OpenCV.

Mỗi khung hình là một vector 1662 số, thứ tự cố định:
    pose  33 điểm × (x, y, z, visibility) = 132
    face 468 điểm × (x, y, z)             = 1404
    tay trái  21 điểm × (x, y, z)         = 63
    tay phải  21 điểm × (x, y, z)         = 63
Bộ phận không phát hiện được thì điền 0.
"""
from __future__ import annotations

N_POSE, N_FACE, N_HAND = 33, 468, 21
POSE_DIM = N_POSE * 4      # 132
FACE_DIM = N_FACE * 3      # 1404
HAND_DIM = N_HAND * 3      # 63
FEATURE_DIM = POSE_DIM + FACE_DIM + 2 * HAND_DIM   # 1662

# vị trí từng phần trong vector 1662
POSE = slice(0, POSE_DIM)
FACE = slice(POSE_DIM, POSE_DIM + FACE_DIM)
LEFT_HAND = slice(FACE.stop, FACE.stop + HAND_DIM)
RIGHT_HAND = slice(LEFT_HAND.stop, FEATURE_DIM)
HANDS = slice(LEFT_HAND.start, FEATURE_DIM)

# chỉ số điểm pose của MediaPipe
L_SHOULDER, R_SHOULDER = 11, 12
L_WRIST, R_WRIST = 15, 16
N_UPPER = 23               # pose 0–22: mặt, vai, tay; 23–32 là hông/chân

SEQUENCE_LENGTH = 30
# Tập ViSignLanguage-Video gói một ký hiệu trong 30 khung trải ~2,5 giây (~12 khung/giây).
# Thu thập và suy luận lấy mẫu cùng nhịp này để chuỗi tự quay khớp với dữ liệu công khai.
CAPTURE_FPS = 12.0
