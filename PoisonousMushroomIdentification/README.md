# 毒蘑菇识别

这是一个基于 `PaddlePaddle` 的蘑菇图像分类工程，用于做蘑菇识别，而不是目标检测。

项目包含：

- 分类数据集整理脚本
- PaddlePaddle 分类训练脚本
- 单图和目录预测脚本
- 训练配置与实验文档
- 已导入真实蘑菇图片数据集

## 项目结构

```text
project/
├─ configs/
│  ├─ poisonous_mushroom_classification.yml
│  └─ poisonous_mushroom_project.yaml
├─ data/
│  ├─ train/
│  ├─ val/
│  ├─ test/
│  └─ labels.txt
├─ runs/
├─ DATASET_SOURCE.md
├─ prepare_dataset.py
├─ train.py
├─ predict.py
├─ requirements.txt
├─ sitecustomize.py
└─ 实验手册.md
```

## 当前数据集

当前项目已经导入真实图片数据集：

- 来源：`Racso777/Mushroom_Dataset`
- 图片数：`1053`
- 类别数：`100`
- 已落地到 `data/`

注意：

- 这份数据更适合“蘑菇物种识别”
- 它不是现成的“有毒/无毒二分类”标注集
- 其中包含一些明显有毒种，如 `death_cap_amanita`、`destroying_angel`、`deadly_webcap`

## 数据格式

支持两种输入方式：

1. 已经分好训练集

```text
your_dataset/
├─ train/
│  ├─ poisonous/
│  └─ edible/
├─ val/
│  ├─ poisonous/
│  └─ edible/
└─ test/
   ├─ poisonous/
   └─ edible/
```

2. 只有类别目录，脚本自动切分

```text
your_dataset/
├─ poisonous/
└─ edible/
```

## 依赖安装

```bash
pip install -r requirements.txt
```

## 准备数据

```bash
python prepare_dataset.py --source_dir <你的数据集目录> --clear_output
```

当前目录里的 `data/README.md`、`data/DATASET_SOURCE.md`、`data/dataset.yaml`、`data/labels.txt`
也已经一并补好，便于后续直接接数据。

如果你想恢复成你自己的数据集，重新执行上面的 `prepare_dataset.py` 即可覆盖。

## 训练

```bash
python train.py
```

例如：

```bash
python train.py --device cpu --epochs 10 --batch-size 8
```

## 预测

单张图片：

```bash
python predict.py --weights runs/classification/best_model.pdparams --image demo.jpg
```

图片目录：

```bash
python predict.py --weights runs/classification/best_model.pdparams --image-dir demo_images
```
