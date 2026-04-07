# 数据来源说明

当前项目中的真实病虫害图片数据来自 Hugging Face 公开数据集：

- 数据集名称：`A2H0H0R1/plant-disease`
- 数据集页面地址：<https://huggingface.co/datasets/A2H0H0R1/plant-disease>
- 数据集下载入口：<https://huggingface.co/datasets/A2H0H0R1/plant-disease/tree/main>
- 默认导入脚本：`import_hf_dataset.py`

## 数据集背景

`A2H0H0R1/plant-disease` 是一个真实可用的植物病害图像分类数据集，适合用于农业病虫害识别模型训练。数据集中包含不同作物和不同病害状态的图像，能够支持多类别分类任务。

这类数据非常适合用来验证一个农业病害分类工程是否具备：

- 图像导入能力
- 多类别训练能力
- 病害类别识别能力
- GPU 训练和推理能力

## 当前项目中的使用方式

项目通过以下命令自动下载并导出该数据集：

```bash
python import_hf_dataset.py
```

脚本完成的工作包括：

- 从 Hugging Face 拉取 `A2H0H0R1/plant-disease`
- 读取数据集中的原始训练数据
- 按 `70% / 20% / 10%` 自动切分为 `train / val / test`
- 将图片导出到本地 `data/train`、`data/val`、`data/test`
- 根据类别信息生成 `data/labels.txt`
- 生成 `data/dataset.yaml`
- 生成 `data/source_dataset.json`
- 更新项目配置 `configs/agricultural_pest_disease_project.yaml`

## 当前导入结果

项目当前导入后的数据摘要保存在：

- `data/source_dataset.json`
- `data/dataset.yaml`
- `data/labels.txt`

导入完成后可以直接用于训练与验证。

## 为什么选择这份数据

选择这份数据有几个实际原因：

- 它是公开可访问的真实病害图片数据集
- 类别丰富，适合多类别病害分类
- 可以直接通过 Hugging Face 下载
- 适合快速搭建一个可运行的病虫害识别工程

## 本地替换数据

如果你后续拿到了更贴合场景的农业病虫害图片数据，例如某种作物的专用病害数据，可以执行：

```bash
python prepare_dataset.py --source_dir <你的数据集目录> --clear_output
```

这样可以保留当前训练和预测流程，只替换数据来源。

## 说明边界

当前数据集适合：

- 植物病害图像分类
- 多类别病害识别
- 分类模型训练与验证

当前数据集不适合直接做：

- 病斑目标检测
- 病害区域分割
- 像素级病变定位
