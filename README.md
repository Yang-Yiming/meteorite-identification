# 陨石分类 – 第八组

最终 F1：**0.81633**（3 模型集成，阈值 0.45，110 个正样本）。
最佳单模型：**0.79365**（small_rpt2_restart_40ep/epoch_10，阈值 0.51）。

## 前置条件

```bash
pip install -r requirements.txt
```

>[!Note] 
> 模型文件使用 Git LFS 追踪，如果 clone 时间过长可以在命令前加 `GIT_LFS_SKIP_SMUDGE=1` 跳过下载。

## 使用最佳模型复现结果

### 下载模型

如果 `train/outputs/` 目录下没有模型文件，从 [百度网盘](https://pan.baidu.com/s/1x9nvZRWyS6g5p6qSFVY23g?pwd=gmrd) 或 [Google Drive](https://drive.google.com/file/d/1Va8S610FRIcxgoKVjw4jSz5AhkMWVHHL/view?usp=sharing) 下载 zip，并解压到 `train/outputs/`，包含

| 检查点 | 架构 | 描述 |
|-----------|-------------|-------------|
| `train/outputs/small_rpt2_restart_40ep/epoch_10.pt` | ConvNeXt Small | 纹理补丁，repeat=2，cosine_restart |
| `train/outputs/sweep_texture/last.pt` | ConvNeXt Tiny | 纹理补丁，repeat=1，cosine |
| `train/outputs/tex_small_rpt2/last.pt` | ConvNeXt Small | 纹理补丁，repeat=2，cosine |

> 随后可以运行 `reproduce_best.sh` 脚本直接得到最佳单模型和 ensemble 模型的预测结果。也可以按照下面方法手动运行。

### 最佳单模型提交 (F1 = 0.7937)

```bash
# 生成最佳单模型的概率 CSV（F1 ≈ 0.7937）
python train/infer_submission.py \
  --checkpoint train/outputs/small_rpt2_restart_40ep/epoch_10.pt \
  --output-csv submission_single.csv \
  --output-prob-csv submission_single_prob.csv
```

修改阈值为 0.51：

```bash
python postprocess/change_threshold.py -i submission_single_prob.csv -o submission_single.csv -t 0.51
```

### 集成提交（F1 = 0.81633）

**步骤 1：为每个模型生成概率 CSV**：

```bash
# 模型 1：Small, rpt2, cosine_restart, epoch 10
python train/infer_submission.py \
  --checkpoint train/outputs/small_rpt2_restart_40ep/epoch_10.pt \
  --output-csv /tmp/sub_sr2.csv \
  --output-prob-csv train/outputs/small_rpt2_restart_40ep/prob_epoch_10.csv

# 模型 2：Tiny, 纹理, 最后一个 epoch
python train/infer_submission.py \
  --checkpoint train/outputs/sweep_texture/last.pt \
  --output-csv /tmp/sub_tex.csv \
  --output-prob-csv train/outputs/sweep_texture/prob_last.csv

# 模型 3：Small, rpt2, cosine, 最后一个 epoch
python train/infer_submission.py \
  --checkpoint train/outputs/tex_small_rpt2/last.pt \
  --output-csv /tmp/sub_sm.csv \
  --output-prob-csv train/outputs/tex_small_rpt2/prob_last.csv
```

**步骤 2：加权集成得到提交**：

```bash
python postprocess/ensemble.py \
  -i train/outputs/small_rpt2_restart_40ep/prob_epoch_10.csv \
     train/outputs/sweep_texture/prob_last.csv \
     train/outputs/tex_small_rpt2/prob_last.csv \
  -w 0.62 0.28 0.10 \
  -t 0.45 \
  -o submission_ensemble.csv
```

## 使用相同配置重新训练

### 准备数据 `silver_data`

将 Kaggle 上的数据文件放在 `data/`, `silver_data` 由原始 `data/` 图像先经过 SAM3 分割，再经过 bbox crop + mask 后处理得到。训练阶段会使用 `silver_data/train/` 和 `silver_data/myval/`；这里也同时生成 `silver_data/test/`，用于保留完整预处理产物。

SAM3 checkpoint 需要放在 `preprocess/sam/model_cache/facebook/sam3/sam3.pt`。如果使用 `batch_stone_mask.py` 的默认路径，可以先把 `data/` 链接到 `preprocess/sam/data/`：

```bash
mkdir -p preprocess/sam/data
ln -s ../../../data/train_images preprocess/sam/data/train_images
ln -s ../../../data/test_images preprocess/sam/data/test_images
ln -s ../../../data/myval preprocess/sam/data/myval
```

生成 train/test/myval 的 SAM mask：

```bash
# 生成 preprocess/sam/output/train 和 preprocess/sam/output/test
python preprocess/sam/batch_stone_mask.py

# 生成 preprocess/sam/output/myval
python preprocess/sam/batch_myval_mask.py \
  --input-dir data/myval/images \
  --output-dir preprocess/sam/output/myval
```

由 mask 和原图生成最终训练用的 `silver_data/`：

```bash
python preprocess/build_silver_data.py --output-root silver_data
```

输出结构应包含：

```text
silver_data/
  train/   # {id}_mask_000.png，用于训练
  myval/   # {id}_mask_000.png，用于验证
  test/    # {id}.jpg，保留预处理后的测试图，实际推理不需要（表现不如原图）
```

### 训练命令

下面三条命令对应最终集成使用的三个模型。baseline 默认值已经写入 `train/utils.py`：40 epochs、SGD、lr=3e-4/3e-3、valid_patch、crop scale 0.18-0.55、cutmix=0、label smoothing=0.1、保存每个 epoch、关闭 W&B。以下命令从 `train/` 目录运行。

```bash
cd train
```

模型 1：最终最佳单模型，ConvNeXt Small + repeat=2 + cosine restart。训练完成后取 `outputs/small_rpt2_restart_40ep/epoch_10.pt`：

```bash
python train_finetune.py \
  --output-dir outputs/small_rpt2_restart_40ep \
  --backbone convnext_small \
  --lr-scheduler cosine_restart
```

模型 2：ConvNeXt Tiny + texture patch + cosine，最终取 `outputs/sweep_texture/last.pt`：

```bash
python train_finetune.py \
  --output-dir outputs/sweep_texture \
  --backbone convnext_tiny \
  --batch-size 16 \
  --train-repeat-factor 1
```

模型 3：ConvNeXt Small + repeat=2 + cosine，最终取 `outputs/tex_small_rpt2/last.pt`：

```bash
python train_finetune.py \
  --output-dir outputs/tex_small_rpt2 \
  --backbone convnext_small
```
