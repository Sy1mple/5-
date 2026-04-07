# 农作物遥感检测

这是一个基于 `PaddlePaddle` 的遥感图像分类项目，用于识别遥感图像中的农作物与地表覆盖场景。当前工程采用分类任务路线，而不是目标检测路线，因此输入是一张遥感图像，输出是该图像所属的场景类别及对应置信度。

这个项目的定位是一个可直接运行的深度学习工程，而不是单纯的数据或脚本集合。项目已经包含真实公开数据集导入、训练、推理、项目配置、实验文档，以及本地数据替换能力，适合继续扩展为课程设计、实验项目或论文原型系统。

## 任务说明

当前任务本质上属于遥感场景分类。项目重点识别的不是单个像素，也不是框选某块地，而是对整幅遥感图片进行场景判断，例如：

- `AnnualCrop`：一年生农作物区域
- `PermanentCrop`：多年生农作物区域
- `Pasture`：草地或牧场
- `HerbaceousVegetation`：草本植被
- `Forest`：森林
- `River`：河流
- `Residential`：居民区

因此，这个项目更适合表达为“农作物遥感识别”或“遥感地表分类”工程。如果后续你需要做严格意义上的遥感目标检测，例如在遥感图像中框出农田地块、病虫害区域、温室大棚或作物边界，就需要再切换到检测任务框架。

## 项目结构

```text
project/
├─ configs/
│  ├─ crop_remote_sensing_classification.yml
│  └─ crop_remote_sensing_project.yaml
├─ data/
│  ├─ train/
│  ├─ val/
│  ├─ test/
│  ├─ labels.txt
│  ├─ dataset.yaml
│  ├─ README.md
│  └─ DATASET_SOURCE.md
├─ runs/
├─ DATASET_SOURCE.md
├─ import_hf_dataset.py
├─ prepare_dataset.py
├─ train.py
├─ predict.py
├─ main.py
├─ requirements.txt
├─ sitecustomize.py
└─ 实验手册.md
```

各部分职责如下：

- `import_hf_dataset.py`：从 Hugging Face 下载并导出公开遥感数据集
- `prepare_dataset.py`：将你自己的本地遥感分类数据整理成项目可用格式
- `train.py`：启动分类模型训练
- `predict.py`：加载训练好的模型做单图或目录预测
- `configs/`：存放模型训练配置和项目元信息
- `data/`：存放数据集与数据元信息
- `runs/`：存放训练结果、模型权重和日志产物

## 当前内置数据集

当前项目已经导入真实公开遥感图片数据集：

- 数据集名称：`timm/eurosat-rgb`
- 数据来源平台：Hugging Face
- 数据任务类型：遥感场景分类
- 类别数量：`10`
- 数据目录：`data/`

该数据集来自 EuroSAT RGB 版本，属于遥感图像分类中的常用公开基准数据集。虽然它并不只包含农作物类别，但其中若干类别与农业场景直接相关，因此适合作为“农作物遥感识别”项目的起始数据。

与农业最相关的类别包括：

- `AnnualCrop`
- `PermanentCrop`
- `Pasture`
- `HerbaceousVegetation`

与地表背景识别相关的类别包括：

- `Forest`
- `River`
- `Residential`
- `Industrial`
- `Highway`
- `SeaLake`

这意味着当前模型既在学习农业类场景，也在学习其他地表背景类别，适合作为遥感场景识别基础模型。

## 环境依赖

项目当前使用的是 `PaddlePaddle` 分类流程，依赖安装方式如下：

```bash
pip install -r requirements.txt
```

如果你使用 GPU 训练，请确保本机 Paddle 与 CUDA/cuDNN 环境匹配。当前项目已经验证过 GPU 可正常启动训练与预测。

## 数据导入方式

### 方式一：直接导入公开数据集

执行：

```bash
python import_hf_dataset.py
```

默认会下载并导出 `timm/eurosat-rgb`，并自动生成：

- `data/train/`
- `data/val/`
- `data/test/`
- `data/labels.txt`
- `data/dataset.yaml`
- `data/source_dataset.json`
- `configs/crop_remote_sensing_project.yaml`

### 方式二：导入本地分类数据

如果你已经有自己的遥感分类数据，可以执行：

```bash
python prepare_dataset.py --source_dir <你的数据集目录> --clear_output
```

支持两种输入格式：

1. 已经切分好的格式

```text
source_dataset/
├─ train/
├─ val/
└─ test/
```

2. 按类别存放，由脚本自动切分

```text
source_dataset/
├─ AnnualCrop/
├─ PermanentCrop/
└─ Pasture/
```

## 训练方式

默认训练：

```bash
python train.py
```

自定义参数训练：

```bash
python train.py --device gpu --epochs 5 --batch-size 64
```

训练完成后会在 `runs/classification/` 下生成：

- `best_model.pdparams`
- `last_model.pdparams`
- `labels.txt`
- `metrics.json`
- `train_config.yaml`

## 预测方式

单张图片预测：

```bash
python predict.py --weights runs/classification/best_model.pdparams --image demo.jpg
```

目录预测：

```bash
python predict.py --weights runs/classification/best_model.pdparams --image-dir demo_images
```

预测结果会输出类别 Top-K 概率，方便快速查看模型对当前遥感图像最可能的分类判断。

## 当前项目边界

当前项目已经能跑通完整流程：

- 数据下载
- 数据落地
- 模型训练
- 模型预测

但当前仍然属于“遥感分类”而不是“遥感检测”。如果后续你要继续扩展，可以考虑以下方向：

- 只保留农业相关类别，做更聚焦的农作物遥感识别
- 合并类别，改成更粗粒度的农业/非农业二分类
- 改造成遥感目标检测项目
- 加入更适合遥感图像的骨干网络或预训练权重
