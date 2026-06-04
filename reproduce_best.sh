# 并行跑三个模型的推理
echo "Starting inference..."
# 模型 1：Small, rpt2, cosine_restart, epoch 10
python train/infer_submission.py \
  --checkpoint train/outputs/small_rpt2_restart_40ep/epoch_10.pt \
  --output-csv /tmp/sub_sr2.csv \
  --output-prob-csv train/outputs/small_rpt2_restart_40ep/prob_epoch_10.csv > /tmp/sr2.log 2>&1 &

# 模型 2：Tiny, 纹理, 最后一个 epoch
python train/infer_submission.py \
  --checkpoint train/outputs/sweep_texture/last.pt \
  --output-csv /tmp/sub_tex.csv \
  --output-prob-csv train/outputs/sweep_texture/prob_last.csv > /tmp/tex.log 2>&1 &

# 模型 3：Small, rpt2, cosine, 最后一个 epoch
python train/infer_submission.py \
  --checkpoint train/outputs/tex_small_rpt2/last.pt \
  --output-csv /tmp/sub_sm.csv \
  --output-prob-csv train/outputs/tex_small_rpt2/prob_last.csv > /tmp/sm.log 2>&1 &

wait

echo "Inference completed."

# 调整最佳单模型阈值得到提交
python postprocess/change_threshold.py -i train/outputs/small_rpt2_restart_40ep/prob_epoch_10.csv -o submission_single.csv -t 0.51

# ensemble
python postprocess/ensemble.py \
  -i train/outputs/small_rpt2_restart_40ep/prob_epoch_10.csv \
     train/outputs/sweep_texture/prob_last.csv \
     train/outputs/tex_small_rpt2/prob_last.csv \
  -w 0.62 0.28 0.10 \
  -t 0.45 \
  -o submission_ensemble.csv
