# 智慧养猪-猪只关键点检测

这是一个基于 `PaddlePaddle` 和 `PaddleDetection` 的猪只关键点检测项目，目标是对猪舍图像中的猪只进行实例级关键点定位，为姿态分析、行为识别、体态评估和养殖监测提供结构化输入。

## 技术路线

本项目采用飞桨官方技术路线：

- 深度学习框架：`PaddlePaddle`
- 检测与关键点工具链：`PaddleDetection`
- 推荐关键点模型方向：`PP-TinyPose`

说明：`PP-TinyPose` 是 PaddleDetection 官方提供的实时关键点检测模型，官方资料中原始应用场景主要是人体关键点。我这里将它作为“猪只关键点检测”的推荐起点，这是基于官方支持通用关键点检测训练能力做出的工程推断；真正落地效果取决于你的猪只关键点标注数据质量和配置调整。

项目目录建议与其他项目平级放置，例如：

```text
PycharmProjects/
├── SmartPigDensity/
└── SmartPigKeypointDetection/
```

## 1. 项目内容

本项目包含：

- COCO 风格关键点数据目录初始化脚本
- PaddleDetection 训练命令封装脚本
- PaddleDetection 推理命令封装脚本
- 飞桨版实验手册
- 数据集与配置说明文档

## 2. 依赖安装

### 2.1 安装 PaddlePaddle

CPU 版本示例：

```bash
pip install paddlepaddle
```

GPU 版本请按飞桨官网与你本机 CUDA 版本对应安装。

### 2.2 PaddleDetection 位置

当前项目已经内置本地 PaddleDetection：

```text
C:\Users\ZZH\PycharmProjects\SmartPigKeypointDetection\third_party\PaddleDetection
```

默认训练和推理脚本都会直接使用这个真实路径。

### 2.3 安装本项目辅助依赖

```bash
pip install -r requirements.txt
```

## 3. 数据格式

本项目按 `PaddleDetection` 的关键点任务思路组织数据，推荐使用 `COCO` 风格关键点标注：

```text
data/
├── annotations/
│   ├── keypoint_train.json
│   ├── keypoint_val.json
│   └── keypoint_test.json
└── images/
    ├── train/
    ├── val/
    └── test/
```

默认关键点定义为 6 点：

1. `nose`
2. `left_ear`
3. `right_ear`
4. `shoulder`
5. `back`
6. `tail_root`

如果你的关键点方案不同，需要同步修改：

- [prepare_dataset.py](C:/Users/ZZH/PycharmProjects/SmartPigKeypointDetection/prepare_dataset.py)
- [configs/pig_keypoint_project.yaml](C:/Users/ZZH/PycharmProjects/SmartPigKeypointDetection/configs/pig_keypoint_project.yaml)
- 你在 PaddleDetection 中实际使用的关键点配置文件

## 4. 初始化数据目录

```bash
python prepare_dataset.py --output_dir data --num-keypoints 6
```

该脚本会：

- 创建图片目录与 `annotations/` 目录
- 生成 COCO 风格关键点标注模板
- 生成项目级元配置 `configs/pig_keypoint_project.yaml`
- 对已有标注 JSON 做基础结构校验

## 5. 训练

训练入口已经切到 `PaddleDetection`，默认脚本是 [train.py](C:/Users/ZZH/PycharmProjects/SmartPigKeypointDetection/train.py)，默认配置是 [configs/paddle/tinypose_bamapig2d_256x192.yml](C:/Users/ZZH/PycharmProjects/SmartPigKeypointDetection/configs/paddle/tinypose_bamapig2d_256x192.yml)。

GPU 训练：

```bash
python train.py --epochs 100 --batch 16 --device gpu
```

CPU 训练：

```bash
python train.py --epochs 100 --batch 8 --device cpu
```

说明：

- 脚本会调用项目内置的 [third_party/PaddleDetection/tools/train.py](C:/Users/ZZH/PycharmProjects/SmartPigKeypointDetection/third_party/PaddleDetection/tools/train.py)
- 默认直接使用原始 [BamaPig2D](C:/Users/ZZH/PycharmProjects/SmartPigKeypointDetection/BamaPig2D) 的 `COCO-style JSON` 标注训练
- 当前先不要加 `--eval`，因为 `23` 点猪关键点的 OKS 评估参数还没有完整改进到 PaddleDetection 的 COCO 评估链路里
- 原来的 Ultralytics 训练脚本保留在 [train_ultralytics.py](C:/Users/ZZH/PycharmProjects/SmartPigKeypointDetection/train_ultralytics.py)

## 6. 推理

单张图片：

```bash
python predict.py --image demo.jpg
```

文件夹或批量图片：

```bash
python predict.py --image-dir demo_images
```

如果你训练出了新的权重，也可以显式指定：

```bash
python predict.py --image demo.jpg --weights runs/paddle/bamapig_tinypose_256x192/model_final.pdparams
```

## 7. 项目结构

```text
SmartPigKeypointDetection/
├── configs/
│   └── pig_keypoint_project.yaml
├── data/
│   ├── annotations/
│   └── images/
├── DATASET_SOURCE.md
├── prepare_dataset.py
├── train.py
├── predict.py
├── requirements.txt
└── 实验手册.md
```

## 8. 说明

- 训练和推理后端已经改为 `PaddlePaddle + PaddleDetection`
- 当前项目默认使用本地内置的 `third_party/PaddleDetection`
- 项目已加入 `numpy 2.x` 与 `imgaug` 的兼容补丁，避免当前环境在导入阶段报错
