cd /inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/InternVLA-A-series
WAN_MODEL_PATH=/inspire/hdd/global_user/zhangjianing-253108140206/dataset/model/wan
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
python util_scripts/infer_wsa1_5_future.py \
    --checkpoint /inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/InternVLA-A-series/outputs/wsa1_5_midtrain_from-humanwam/2026_12_15_16_59_59/checkpoints/020000/pretrained_model \
    --dataset-root /inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/InternVLA-A-series/data/RoboTwin-LeRobot-v30-EEF/blocks_ranking_rgb/aloha-agilex_clean_50 \
    --output "$PWD/outputs/future/$(date +%Y%m%d_%H%M%S)" \
    --device cuda:0 \
    --seed 420 \
    --omega-checkpoint /inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/DATASET/model/vggt-omega/vggt_omega_1b_256_text.pt \
    --text-encoder-path "$WAN_MODEL_PATH/models_t5_umt5-xxl-enc-bf16.pth" \
    --tokenizer-path "$WAN_MODEL_PATH/google/umt5-xxl"