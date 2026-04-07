# 数据来源说明

当前项目中的真实遥感图片数据来自 Hugging Face 公开数据集：

- 数据集名称：`timm/eurosat-rgb`
- 数据集页面地址：<https://huggingface.co/datasets/timm/eurosat-rgb>
- 数据集下载入口：<https://huggingface.co/datasets/timm/eurosat-rgb/tree/main>
- 默认导入脚本：`import_hf_dataset.py`

## 数据集背景

`timm/eurosat-rgb` 是 EuroSAT 的 RGB 版本数据集，常用于遥感图像场景分类研究。数据来源于卫星遥感影像，经过分类整理后形成多个地表场景类别。该数据集不是针对单一农作物品种设计的专用数据，而是一个较通用的遥感场景分类基准。

这类数据非常适合用来验证一个遥感分类工程是否具备：

- 图像导入能力
- 分类训练能力
- 多类别识别能力
- GPU 训练和预测能力

因此它非常适合作为当前项目的首个真实可用数据集。

## 当前项目中的使用方式

项目通过以下命令自动下载并导出该数据集：

```bash
python import_hf_dataset.py
```

脚本完成的工作包括：

- 从 Hugging Face 拉取 `timm/eurosat-rgb`
- 读取数据集中的 `train`、`validation`、`test` 划分
- 将图片导出到本地 `data/train`、`data/val`、`data/test`
- 根据类别信息生成 `data/labels.txt`
- 生成 `data/dataset.yaml`
- 生成 `data/source_dataset.json`
- 更新项目配置 `configs/crop_remote_sensing_project.yaml`

## 当前导入结果

项目当前导入后的数据摘要保存在：

- `data/source_dataset.json`
- `data/dataset.yaml`
- `data/labels.txt`

当前数据集包含：

- 类别数：`10`
- 训练集：`16200`
- 验证集：`5400`
- 测试集：`5400`

## 类别说明

EuroSAT RGB 中包含 10 个场景类别，常见类别包括：

- `AnnualCrop`
- `PermanentCrop`
- `Pasture`
- `HerbaceousVegetation`
- `Forest`
- `River`
- `Residential`
- `Industrial`
- `Highway`
- `SeaLake`

其中与农业和作物场景最相关的类别为：

- `AnnualCrop`
- `PermanentCrop`
- `Pasture`
- `HerbaceousVegetation`

因此，当前项目虽然命名为“农作物遥感检测”，但更准确地说，它当前完成的是“农作物与地表覆盖相关的遥感分类任务”。

## 为什么选择这份数据

选择这份数据有几个现实原因：

- 它是公开可下载的真实遥感图像数据集
- 数据量足够支撑分类模型训练验证
- 已经有标准的训练/验证/测试划分
- 导入成本低，适合快速搭建可运行项目
- 对农业相关类别有直接覆盖

## 本地替换数据

如果你后续拿到了更适合农业场景的专用遥感数据，例如只包含农田类型、作物种类或种植区域分类的数据，可以直接使用：

```bash
python prepare_dataset.py --source_dir <你的数据集目录> --clear_output
```

这样可以保留当前项目训练和预测流程不变，只替换数据来源。

## 说明边界

当前数据集不是：

- 遥感目标检测框数据集
- 像素级语义分割数据集
- 作物病虫害精细识别数据集

所以当前工程适合做分类任务验证，不适合直接回答“图中某块农田的精确边界在哪里”这类检测或分割问题。
