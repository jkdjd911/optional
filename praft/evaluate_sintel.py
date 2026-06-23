import os
import sys
import argparse
import torch
import numpy as np

# 添加 core 目录到 Python 路径
sys.path.append('core')

from core.utils.utils import InputPadder
import core.datasets
from core.raft import RAFT
from core.utils import frame_utils

def write_flo(filename, flow):
    """ 生成符合 MPI-Sintel Benchmark 规范的 .flo 文件 """
    with open(filename, 'wb') as f:
        np.array([202021.25], dtype=np.float32).tofile(f)  # 正确的 Magic Number
        np.array([flow.shape[1]], dtype=np.int32).tofile(f)  # 宽度
        np.array([flow.shape[0]], dtype=np.int32).tofile(f)  # 高度
        flow.astype(np.float32).tofile(f)  # 写入光流数据


@torch.no_grad()
def validate_sintel_test(model, iters=32, output_dir="output_sintel_test"):
    """ 在 Sintel 测试集（test）上运行 RAFT，并生成 .flo 文件，符合 MPI-Sintel Benchmark 目录结构 """
    model.eval()
    os.makedirs(output_dir, exist_ok=True)

    for dstype in ['clean', 'final']:  # 处理 Clean 和 Final 版本
        val_dataset = core.datasets.MpiSintel(split='test', dstype=dstype)

        print(f"Processing Sintel {dstype} test dataset...")

        for val_id in range(len(val_dataset)):
            data = val_dataset[val_id]
            image1, image2, metadata = data  # 获取 metadata
            scene = metadata[0]  # **获取场景名称，例如 "ambush_1"**
            frame_id = metadata[1]  # **获取帧 ID，例如 1, 2, 3...**

            # **创建符合 MPI-Sintel Benchmark 要求的目录结构**
            output_subdir = os.path.join(output_dir, dstype, scene)
            os.makedirs(output_subdir, exist_ok=True)

            image1 = image1[None].cuda()
            image2 = image2[None].cuda()

            print(f"Processing frame {frame_id} in {scene} ({val_id + 1}/{len(val_dataset)})")

            padder = InputPadder(image1.shape)
            image1, image2 = padder.pad(image1, image2)

            # **计算光流**
            _, flow_pr = model(image1, image2, iters=iters, test_mode=True)
            flow = padder.unpad(flow_pr[0]).cpu().numpy().transpose(1, 2, 0)  # (H, W, 2)

            # **生成 frame_xxxx.flo**
            flow_filename = os.path.join(output_subdir, f'frame_{frame_id:04d}.flo')

            # **保存 .flo 文件**
            write_flo(flow_filename, flow)

    print(f"Sintel test set processing complete. Results saved in {output_dir}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="模型路径", default="models/praft-sintel38.pth")
    parser.add_argument("--iters", type=int, default=32, help="RAFT 迭代次数")
    parser.add_argument("--output_dir", type=str, default="output_sintel_test", help="结果保存目录")
    args = parser.parse_args()

    # **确保 mixed_precision 存在，避免 AttributeError**
    args.mixed_precision = False

    # **加载 RAFT 模型**
    model = torch.nn.DataParallel(RAFT(args))
    model.load_state_dict(torch.load(args.model))
    model = model.module
    model.cuda()
    model.eval()

    # **运行 Sintel 测试集推理**
    validate_sintel_test(model, iters=args.iters, output_dir=args.output_dir)
