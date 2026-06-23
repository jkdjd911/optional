import cv2
import numpy as np
import torch
import torch.nn.functional as F
from segment_anything.sam2.build_sam import build_sam2
from segment_anything.sam2.sam2_image_predictor import SAM2ImagePredictor

class SAMSIFTFlow:
    def __init__(self, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        #self.predictor = SAM2ImagePredictor(build_sam2(sam_cfg, sam_ckpt, device=self.device))

        self.sam_ckpt = "segment_anything/checkpoints/sam2.1_hiera_large.pt"
        self.sam_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"

        self.step_size = 1
        self.sift = cv2.SIFT_create()

    def get_attn_map(self, query_feat, key_feat, query_point):
        B, C, H, W = query_feat.shape
        query = query_feat[:, :, query_point[1], query_point[0]]
        attn_map = torch.sum(key_feat * query.reshape(B, C, 1, 1), dim=1).squeeze() / torch.tensor(C).float().sqrt()
        attn_map = attn_map.flatten().softmax(dim=-1).reshape(H, W)
        min_val, max_val = attn_map.min(), attn_map.max()
        return (attn_map - min_val) / (max_val - min_val)

    def compute_sift_features(self, gray):
        kp = [cv2.KeyPoint(x, y, self.step_size) for y in range(0, gray.shape[0], self.step_size)
              for x in range(0, gray.shape[1], self.step_size)]
        return self.sift.compute(gray, kp)

    def compute_flow(self, image0, image1):

        # 确保输入是 RGB 格式的 numpy 图像
        if isinstance(image0, torch.Tensor):
            image0 = image0.detach().cpu().permute(1, 2, 0).numpy()
            image0 = (image0 * 255).astype(np.uint8) if image0.max() <= 1.0 else image0.astype(np.uint8)

        if isinstance(image1, torch.Tensor):
            image1 = image1.detach().cpu().permute(1, 2, 0).numpy()
            image1 = (image1 * 255).astype(np.uint8) if image1.max() <= 1.0 else image1.astype(np.uint8)

        assert isinstance(image0, np.ndarray) and image0.ndim == 3 and image0.shape[2] == 3

        h, w = image0.shape[:2]

        gray0 = cv2.cvtColor(image0, cv2.COLOR_RGB2GRAY)
        gray1 = cv2.cvtColor(image1, cv2.COLOR_RGB2GRAY)

        _, sift_des0 = self.compute_sift_features(gray0)
        _, sift_des1 = self.compute_sift_features(gray1)

        sift_des0 = sift_des0.reshape((h, w, 128)).astype(np.float32) / 255
        sift_des1 = sift_des1.reshape((h, w, 128)).astype(np.float32) / 255

        t_des0 = torch.tensor(sift_des0).permute(2, 0, 1).unsqueeze(0).to(self.device)
        t_des1 = torch.tensor(sift_des1).permute(2, 0, 1).unsqueeze(0).to(self.device)

        self.predictor0 = SAM2ImagePredictor(build_sam2(self.sam_cfg, self.sam_ckpt, device=self.device))
        self.predictor0.set_image(image0)
        assert self.predictor0.get_image_embedding() is not None, "image0 设置失败"
        feats0 = [self.predictor0.get_image_embedding()] + self.predictor0._features["high_res_feats"]

        self.predictor1 = SAM2ImagePredictor(build_sam2(self.sam_cfg, self.sam_ckpt, device=self.device))
        self.predictor1.set_image(image1)
        assert self.predictor1.get_image_embedding() is not None, "image1 设置失败"
        feats1 = [self.predictor1.get_image_embedding()] + self.predictor1._features["high_res_feats"]

        query_feat = feats0[0]
        key_feat = feats1[0]
        fh, fw = query_feat.shape[2], query_feat.shape[3]

        flow = torch.zeros(2, h, w).to(self.device)
        for y in range(0, h):
            for x in range(0, w):
                qx = int((x / w) * fw)
                qy = int((y / h) * fh)
                query_point_sam = [qx, qy]
                query_point_sift = [x, y]

                #attn1
                attn1 = self.get_attn_map(query_feat, key_feat, query_point_sam)
                attn1 = F.interpolate(attn1.unsqueeze(0).unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False)
                attn1 = attn1.squeeze() > 0.1

                #attn2
                attn2 = self.get_attn_map(t_des0, t_des1, query_point_sift)
                attn2 = F.interpolate(attn2.unsqueeze(0).unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False)
                attn2 = attn2.squeeze() > 0.8

                #attn3
                attn2 = attn2.to(attn1.device)
                attn3 = attn1 & attn2
                if attn3.sum() > 0:
                    max_idx = torch.argmax(attn3.float().flatten())
                    tgt_y, tgt_x = divmod(max_idx.item(), w)
                    flow[:, y, x] = torch.tensor([tgt_x - x, tgt_y - y], device=self.device)


        #return F.interpolate(flow.unsqueeze(0), scale_factor=1 / 8, mode='bilinear', align_corners=False).squeeze(0)
        return flow






