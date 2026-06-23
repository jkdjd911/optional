import os
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F
from PIL import Image
from segment_anything.sam2.build_sam import build_sam2
from segment_anything.sam2.sam2_image_predictor import SAM2ImagePredictor
from tqdm import tqdm
from core.utils import flow_viz

np.random.seed(3)

def show_mask(mask, ax, random_color=False, borders=True):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30 / 255, 144 / 255, 255 / 255, 0.6])
    h, w = mask.shape[-2:]
    mask = mask.astype(np.uint8)
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    if borders:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contours = [cv2.approxPolyDP(contour, epsilon=0.01, closed=True) for contour in contours]
        mask_image = cv2.drawContours(mask_image, contours, -1, (1, 1, 1, 0.5), thickness=2)
    ax.imshow(mask_image)


def show_points(coords, labels, ax, marker_size=375):
    pos_points = coords[labels == 1]
    neg_points = coords[labels == 0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white',
               linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white',
               linewidth=1.25)


def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='green', facecolor=(0, 0, 0, 0), lw=2))


def show_masks(image, masks, scores, point_coords=None, box_coords=None, input_labels=None, borders=True):
    for i, (mask, score) in enumerate(zip(masks, scores)):
        plt.figure(figsize=(10, 10))
        plt.imshow(image)
        show_mask(mask, plt.gca(), borders=borders)
        if point_coords is not None:
            assert input_labels is not None
            show_points(point_coords, input_labels, plt.gca())
        if box_coords is not None:
            show_box(box_coords, plt.gca())
        if len(scores) > 1:
            plt.title(f"Mask {i + 1}, Score: {score:.3f}", fontsize=18)
        plt.axis('off')
        plt.show()


def get_attn_map(query_feat, key_feat, query_point):
    B, C, H, W = query_feat.shape
    query = query_feat[:, :, query_point[1], query_point[0]]
    attn_map = torch.sum(key_feat * query.reshape(B, C, 1, 1), dim=1).squeeze() / torch.tensor(C).float().sqrt()
    attn_map = attn_map.flatten().softmax(dim=-1).reshape(H, W)
    max_val = attn_map.max()
    min_val = attn_map.min()
    attn_map = (attn_map - min_val) / (max_val - min_val)
    return attn_map


def compute_sift_features(gray, step_size, sift):
    kp = [cv2.KeyPoint(x, y, step_size) for y in range(0, gray.shape[0], step_size)
          for x in range(0, gray.shape[1], step_size)]
    return sift.compute(gray, kp)


# 配置路径
#image0_path = "segment_anything/notebooks/images/frame_0016.png"
#image1_path = "segment_anything/notebooks/images/frame_0025.png"
image0_path = "segment_anything/notebooks/images/7_1.png"
image1_path = "segment_anything/notebooks/images/7_2.png"
sam2_checkpoint = "segment_anything/checkpoints/sam2.1_hiera_large.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
output_dir = "picture"

#像素位置
input_point = np.array([[475, 189]])#头发、
#input_point = np.array([[905, 262]])#苹果
#input_point = np.array([[839, 412]])#遮挡1
#input_point = np.array([[18, 106]])#遮挡2
#input_point = np.array([[315, 423]])#遮挡3
input_label = np.array([1])
os.makedirs(output_dir, exist_ok=True)

# 设备选择
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# 图像读取
image0 = np.array(Image.open(image0_path).convert("RGB"))
image1 = np.array(Image.open(image1_path).convert("RGB"))

image0_small = cv2.resize(image0, (image0.shape[1] , image0.shape[0] ), interpolation=cv2.INTER_LINEAR)
image1_small = cv2.resize(image1, (image1.shape[1] , image1.shape[0] ), interpolation=cv2.INTER_LINEAR)

gray0 = cv2.cvtColor(image0_small, cv2.COLOR_RGB2GRAY)
gray1 = cv2.cvtColor(image1_small, cv2.COLOR_RGB2GRAY)

h, w = image0_small.shape[:2]
flow = np.zeros((h, w, 2), dtype=np.float32)

# SAM2 初始化
sam_model = build_sam2(model_cfg, sam2_checkpoint, device)
predictor = SAM2ImagePredictor(sam_model)

# SAM 特征提取（attn_map1）
predictor.set_image(image0_small)
feats0 = [predictor.get_image_embedding()] + predictor._features["high_res_feats"]
predictor.set_image(image1_small)
feats1 = [predictor.get_image_embedding()] + predictor._features["high_res_feats"]
level = 0
query_feat = feats0[level]
key_feat = feats1[level]
fh, fw = query_feat.shape[2], query_feat.shape[3]


# -------- SIFT 特征提取与注意力计算（attn_map2） --------
sift = cv2.SIFT_create()
step_size = 1

# 计算 SIFT 描述符
_, sift_des0 = compute_sift_features(gray0, step_size, sift)
_, sift_des1 = compute_sift_features(gray1, step_size, sift)

# 重塑为 [B, C, H, W] 格式
sift_des0 = sift_des0.reshape((h // step_size, w // step_size, 128)).astype(np.float32) / 255
sift_des1 = sift_des1.reshape((h // step_size, w // step_size, 128)).astype(np.float32) / 255
t_des0 = torch.tensor(sift_des0).permute(2, 0, 1).unsqueeze(0)  # [1, 128, H, W]
t_des1 = torch.tensor(sift_des1).permute(2, 0, 1).unsqueeze(0)




# 从 attn3 中找最大注意力点作为正向匹配目标

# 遍历每个像素点
for y in tqdm(range(0, h, 1), desc="Rows"):
    for x in tqdm(range(0, w, 1), leave=False):
        query_point_sam = [int((x / w) * fw), int((y / h) * fh)]
        query_point_sift = [x, y]

        # attn1
        attn1 = get_attn_map(query_feat, key_feat, query_point_sam)
        attn1 = F.interpolate(attn1.unsqueeze(0).unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False)
        attn1 = attn1.squeeze().cpu() > 0.1

        # attn2
        attn2 = get_attn_map(t_des0, t_des1, query_point_sift)
        attn2 = F.interpolate(attn2.unsqueeze(0).unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False)
        attn2 = attn2.squeeze().cpu() > 0.8

        attn3 = attn1 & attn2
        if attn3.sum() == 0:
            continue
        max_idx = torch.argmax(attn3.float().flatten())
        tgt_y, tgt_x = divmod(max_idx.item(), w)#fmap2上特征位置

        # 反向验证图2到图1
        rev_q_sam = [int((tgt_x / w) * fw), int((tgt_y / h) * fh)]
        rev_q_sift = [tgt_x, tgt_y]

        rev_attn1 = get_attn_map(key_feat, query_feat, rev_q_sam)
        rev_attn1 = F.interpolate(rev_attn1.unsqueeze(0).unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False)
        rev_attn1 = rev_attn1.squeeze().cpu() > 0.1

        rev_attn2 = get_attn_map(t_des1, t_des0, rev_q_sift)
        rev_attn2 = F.interpolate(rev_attn2.unsqueeze(0).unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False)
        rev_attn2 = rev_attn2.squeeze().cpu() > 0.8

        rev_attn3 = rev_attn1 & rev_attn2
        if rev_attn3.sum() == 0:
            continue
        rev_max_idx = torch.argmax(rev_attn3.float().flatten())
        rev_y, rev_x = divmod(rev_max_idx.item(), w)

        # 验证前后流的一致性
        if np.sqrt((rev_x - x) ** 2 + (rev_y - y) ** 2) <= 2:
            flow[y, x] = [tgt_x - x, tgt_y - y]#保留光流
            #print(f"Flow at ({x}, {y}): dx = {tgt_x - x}, dy = {tgt_y - y}")


valid_count = np.sum(np.linalg.norm(flow, axis=2) > 0)
print(f"有效光流像素数量: {valid_count}/{h*w}")

flow_module = flow_viz.flow_to_image(flow, convert_to_bgr=False)
output_path = f'picture/99_flow_filtered.png'
Image.fromarray(flow_module).save(output_path)
plt.show()


def visualize_flow(flow):
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

flow_vis = visualize_flow(flow)
plt.imsave(os.path.join(output_dir, "5_flow_filtered.png"), flow_vis)
plt.show()
