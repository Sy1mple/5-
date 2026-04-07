# 农业病虫害识别

这是一个基于 `PaddlePaddle` 的农业病虫害图像分类项目，用于识别作物叶片或植株图像中的病害类别。当前工程采用分类任务路线，因此输入是一张病虫害图片，输出是病害类别及对应置信度。

项目已经包含真实公开数据集导入、训练、推理、项目配置、本地数据替换能力和独立实验文档，适合直接作为课程设计、实验项目或原型系统使用。

## 任务说明

当前项目的目标是识别农业病虫害图像对应的病害类别。项目更适合解决以下问题：

- 这张叶片图片属于哪种病害
- 这张叶片图片是否健康
- 这张图片最可能属于哪几个病害类别

它不解决目标框定位问题，因此不适合回答“病斑具体在哪一块区域”这种检测或分割问题。

## 项目结构

```text
project/
├─ configs/
│  ├─ agricultural_pest_disease_classification.yml
│  └─ agricultural_pest_disease_project.yaml
├─ data/
│  ├─ train/
│  ├─ val/
│  ├─ test/
│  ├─ labels.txt
│  ├─ dataset.yaml
│  ├─ source_dataset.json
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

- `import_hf_dataset.py`：从 Hugging Face 下载并导出公开病害图片数据集
- `prepare_dataset.py`：整理你自己的本地病虫害分类数据
- `train.py`：训练分类模型
- `predict.py`：加载模型做单图或目录预测
- `configs/`：训练配置和项目元信息
- `data/`：数据集及其说明
- `runs/`：训练权重、指标和输出结果

## 当前内置数据集

当前项目已经导入真实公开病害图片数据集：

- 数据集名称：`A2H0H0R1/plant-disease`
- 数据来源平台：Hugging Face
- 数据任务类型：植物病害图像分类
- 数据目录：`data/`

这份数据集覆盖多种作物及病害类别，适合做农业病虫害识别基础训练。

## 环境依赖

安装依赖：

```bash
pip install -r requirements.txt
```

如果使用 GPU 训练，请确保 Paddle 与 CUDA/cuDNN 环境兼容。项目会优先支持 GPU 训练与推理。

## 数据导入方式

### 方式一：导入公开病害数据集

执行：

```bash
python import_hf_dataset.py
```

默认会下载并导出 `A2H0H0R1/plant-disease`，并自动生成：

- `data/train/`
- `data/val/`
- `data/test/`
- `data/labels.txt`
- `data/dataset.yaml`
- `data/source_dataset.json`
- `configs/agricultural_pest_disease_project.yaml`

### 方式二：导入本地病害数据

如果你已经有自己的病虫害分类数据，可以执行：

```bash
python prepare_dataset.py --source_dir <你的数据集目录> --clear_output
```

支持已切分和自动切分两种分类目录结构。

## 训练方式

默认训练：

```bash
python train.py
```

GPU 训练示例：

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

预测结果会输出 Top-K 类别概率。

## 当前项目边界

当前项目已经打通：

- 数据下载
- 数据落地
- 模型训练
- 模型预测

但当前仍然属于“病虫害分类”而不是“病斑检测”或“病害分割”。如果后续需要，可以继续扩展成检测或分割项目。
