#!/bin/bash
#mkdir -p checkpoints
python -u train.py --name praft-chairs38 --stage chairs --validation chairs --gpus 0 1 2 --num_steps 100000 --batch_size 12 --lr 0.0004 --image_size 368 496 --wdecay 0.0001
python -u train.py --name praft-things38 --stage things --validation sintel --restore_ckpt checkpoints/praft-chairs38.pth --gpus 0 1 2 --num_steps 120000 --batch_size 6 --lr 0.000125 --image_size 400 720 --wdecay 0.0001
#python -u train.py --name praft-sintel38 --stage sintel --validation sintel --restore_ckpt checkpoints/praft-things38-best.pth --gpus 0 1 --num_steps 100000 --batch_size 6 --lr 0.000125 --image_size 368 768 --wdecay 0.00001 --gamma=0.85
#python -u train.py --name praft-kitti38  --stage kitti --validation kitti --restore_ckpt checkpoints/praft-sintel38.pth --gpus 0 1 --num_steps 50000 --batch_size 6 --lr 0.0001 --image_size 288 960 --wdecay 0.00001 --gamma=0.85
#python train.py --name praft-hd1k38 --stage hd1k --validation kitti --restore_ckpt models/praft-kitti38.pth --gpus 0 1 --num_steps 50000 --batch_size 6