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
image0_path = "segment_anything/notebooks/images/frame_0016.png"
image1_path = "segment_anything/notebooks/images/frame_0025.png"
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
gray0 = cv2.cvtColor(image0, cv2.COLOR_RGB2GRAY)
gray1 = cv2.cvtColor(image1, cv2.COLOR_RGB2GRAY)
h, w = image0.shape[:2]

# SAM2 初始化
sam_model = build_sam2(model_cfg, sam2_checkpoint, device)
predictor = SAM2ImagePredictor(sam_model)

# SAM 特征提取（attn_map1）
predictor.set_image(image0)
feats0 = [predictor.get_image_embedding()] + predictor._features["high_res_feats"]
predictor.set_image(image1)
feats1 = [predictor.get_image_embedding()] + predictor._features["high_res_feats"]
level = 0
query_feat = feats0[level]
key_feat = feats1[level]
fh, fw = query_feat.shape[2], query_feat.shape[3]
x, y = input_point[0]
query_point_sam = [int((x / w) * fw), int((y / h) * fh)]
attn_map1 = get_attn_map(query_feat, key_feat, query_point_sam)
attn_map1 = attn_map1.squeeze(0)
attn_map1 = F.interpolate(attn_map1[None, None], size=(h, w), mode='bilinear', align_corners=False)
attn_map1 = attn_map1.squeeze(0).squeeze(0).cpu().numpy() > 0.1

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

# 查询点坐标
query_point_sift = [input_point[0][0] // step_size, input_point[0][1] // step_size]

# 使用统一的 get_attn_map 函数
attn_map2 = get_attn_map(t_des0, t_des1, query_point_sift)  # [H, W]
attn_map2 = F.interpolate(attn_map2.unsqueeze(0).unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False)
attn_map2 = attn_map2.squeeze().cpu().numpy() > 0.8

# 融合注意力（attn_map3）
attn_map3 = attn_map1 * attn_map2
attn_tensor = torch.tensor(attn_map3.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)

# 从 attn3 中找最大注意力点作为正向匹配目标
max_idx = torch.argmax(attn_tensor.flatten())
tgt_y, tgt_x = divmod(max_idx.item(), w)
print(tgt_y, tgt_x)
output_point = np.array([[tgt_x, tgt_y]])#遮挡3

# ============ 反向检查 ============

# 构造反向查询点（在图2的 tgt_x, tgt_y）
rev_query_point_sam = [int((tgt_x / w) * fw), int((tgt_y / h) * fh)]
rev_query_point_sift = [tgt_x, tgt_y]

# SAM反向
rev_attn1 = get_attn_map(key_feat, query_feat, rev_query_point_sam)
rev_attn1 = F.interpolate(rev_attn1.unsqueeze(0).unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False)
rev_attn1 = rev_attn1.squeeze().cpu() > 0.1

# SIFT反向
rev_attn2 = get_attn_map(t_des1, t_des0, rev_query_point_sift)
rev_attn2 = F.interpolate(rev_attn2.unsqueeze(0).unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False)
rev_attn2 = rev_attn2.squeeze().cpu() > 0.8

# 反向交集
rev_attn3 = rev_attn1 & rev_attn2
rev_attn_tensor = rev_attn3.float()
if rev_attn_tensor.sum() > 0:
    rev_max_idx = torch.argmax(rev_attn_tensor.flatten())
    rev_y, rev_x = divmod(rev_max_idx.item(), w)
    # 判断是否回到原点
    dist = np.sqrt((rev_x - x)**2 + (rev_y - y)**2)
    if dist <= 200:
        # 匹配成功，输出 flow
        flow = np.zeros((h, w, 2), dtype=np.float32)
        flow[y, x] = [tgt_x - x, tgt_y - y]
    else:
        print("⚠️ 前后不一致，剔除该点光流")
        flow = np.zeros((h, w, 2), dtype=np.float32)
else:
    print("⚠️ 图2无法回指，剔除该点光流")
    flow = np.zeros((h, w, 2), dtype=np.float32)







# 保存四张图像
fig1 = plt.figure(figsize=(10, 10))
plt.imshow(image0)
show_points(input_point, input_label, plt.gca(), marker_size=50)
plt.axis('on')
fig1.savefig(os.path.join(output_dir, "0_image_point.png"))
plt.show()

fig2 = plt.figure(figsize=(10, 10))
plt.imshow(image1)
show_mask(attn_map1.astype(np.uint8), plt.gca(), random_color=False, borders=False)
fig2.savefig(os.path.join(output_dir, "1_attn_sam.png"))
plt.show()

fig3 = plt.figure(figsize=(10, 10))
plt.imshow(image1)
show_mask(attn_map2.astype(np.uint8), plt.gca(), random_color=False, borders=False)
fig3.savefig(os.path.join(output_dir, "2_attn_sift.png"))
plt.show()

fig4 = plt.figure(figsize=(10, 10))
plt.imshow(image1)
show_mask(attn_map3.astype(np.uint8), plt.gca(), random_color=False, borders=False)
fig4.savefig(os.path.join(output_dir, "3_attn_cross.png"))
plt.show()

fig5 = plt.figure(figsize=(10, 10))
plt.imshow(image1)
show_points(output_point, input_label, plt.gca(), marker_size=50)
plt.axis('on')
fig1.savefig(os.path.join(output_dir, "4_imageflow_point.png"))
plt.show()

print("✅ 四张图已保存至:", os.path.abspath(output_dir))

# 可视化光流
import matplotlib.colors as mcolors
import matplotlib.cm as cm



# 从 attn3 中找最大注意力点作为正向匹配目标
flow = np.zeros((h//32, w//32, 2), dtype=np.float32)
image0_small = cv2.resize(image0, (image0.shape[1] // 32, image0.shape[0] // 32), interpolation=cv2.INTER_LINEAR)
image1_small = cv2.resize(image1, (image1.shape[1] // 32, image1.shape[0] // 32), interpolation=cv2.INTER_LINEAR)
h=h//32
w=w//32
fh=fh//32
fw=fw//32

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
        tgt_y, tgt_x = divmod(max_idx.item(), w)

        # 反向验证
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
        if np.sqrt((rev_x - x) ** 2 + (rev_y - y) ** 2) <= 200:
            flow[x, y] = [tgt_x, tgt_y]
            print(f'flow[]')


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
