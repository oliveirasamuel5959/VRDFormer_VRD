python inference.py \
    --mode stage1 \
    --output_dir output/inference/stage1/$(date +%Y%m%d_%H%M%S)/ \
    --video /home/samuel/Downloads/Normal_Videos_for_Event_Recognition/Normal_Videos_781_x264.mp4 \
    --max_frames 60 \
    --stage1_ckpt data/ckpts/20261130/vidorsmall_stage1/checkpoint0049.pth \
    --stage1_config configs/vidorsmall_stage1.json \
    --dataset vidorsmall \
    --device cpu
