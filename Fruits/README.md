# 基于 PaddlePaddle 的 CNN 果蔬成熟识别项目

这个项目使用飞桨 `PaddlePaddle` 和一个轻量级 CNN 网络，对果蔬图片进行成熟度分类。

## 1. 适用场景

- 香蕉未成熟 / 成熟
- 芒果未成熟 / 成熟
- 混合水果成熟度识别

你可以把“类别”直接定义成业务标签，例如：

- `apple_unripe`
- `apple_ripe`
- `banana_unripe`
- `banana_ripe`
- `tomato_half_ripe`

## 2. 项目结构

```text
Fruits/
├─ data/
│  ├─ train/
│  │  ├─ apple_unripe/
│  │  ├─ apple_ripe/
│  │  ├─ banana_unripe/
│  │  └─ banana_ripe/
│  └─ val/
│     ├─ apple_unripe/
│     ├─ apple_ripe/
│     ├─ banana_unripe/
│     └─ banana_ripe/
├─ checkpoints/
├─ dataset.py
├─ model.py
├─ train.py
├─ predict.py
└─ requirements.txt
```

## 3. 数据集要求

训练集和验证集都采用“按类别分文件夹”的方式：

```text
data/train/apple_ripe/xxx.jpg
data/train/apple_ripe/yyy.jpg
data/train/apple_unripe/zzz.jpg
data/val/apple_ripe/001.jpg
```

要求：

- 每个类别至少准备几十张图片，越多越好
- 图片尽量覆盖不同光照、角度、背景
- 训练集和验证集类别目录必须一致

项目里已经附带了一份更贴近真实场景的成熟度数据，并已经按项目目录导出完成：

```text
data/
├─ train/
│  ├─ banana_unripe/
│  ├─ banana_ripe/
│  ├─ mango_unripe/
│  └─ mango_ripe/
└─ val/
   ├─ banana_unripe/
   ├─ banana_ripe/
   ├─ mango_unripe/
   └─ mango_ripe/
```

你现在可以直接训练；如果后续要重新生成同一份数据目录，可以运行：

```bash
python prepare_dataset.py
```

数据来源说明见：

- `data/DATASET_SOURCE.md`

## 4. 安装依赖

```bash
pip install -r requirements.txt
```

如果你使用 GPU 版飞桨，请按自己的 CUDA 版本安装对应的 `paddlepaddle-gpu`。

## 5. 开始训练

```bash
python train.py --train_dir data/train --val_dir data/val --epochs 30 --batch_size 32 --image_size 128 --device cpu
```

如果本机已正确安装 GPU 版飞桨：

```bash
python train.py --train_dir data/train --val_dir data/val --epochs 30 --batch_size 32 --image_size 128 --device gpu
```

训练完成后会在 `checkpoints/` 下生成：

- `best_model.pdparams`
- `latest_model.pdparams`
- `labels.json`

## 6. 单张图片预测

```bash
python predict.py --image_path demo.jpg --model_path checkpoints/best_model.pdparams --label_path checkpoints/labels.json --device cpu
```

输出示例：

```text
预测类别: banana_ripe
置信度: 0.9634
各类别概率:
  apple_ripe: 0.0120
  apple_unripe: 0.0061
  banana_ripe: 0.9634
  banana_unripe: 0.0185
```

## 7. 后续可扩展方向

- 替换为更深的 CNN 或 MobileNet
- 加入测试集评估和混淆矩阵
- 接入 Flask / FastAPI 做网页识别
- 导出为部署模型用于小程序或边缘设备

## 8. 建议

如果你现在还没有果蔬成熟度数据集，建议你先自己按类别整理图片，再直接用本项目训练。这个版本已经具备完整的训练和推理闭环，适合作为课程设计、毕业设计、比赛原型或实验项目起点。
