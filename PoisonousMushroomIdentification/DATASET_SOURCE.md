# 数据来源说明

当前项目中的真实图片数据来自 Hugging Face 数据集：

- 数据集名：`Racso777/Mushroom_Dataset`
- 数据集页面：<https://huggingface.co/datasets/Racso777/Mushroom_Dataset>
- 导入脚本：`import_hf_dataset.py`

## 当前导入结果

当前仓库已经将该数据集导入到 `data/` 目录下，导入结果记录见：

- `data/source_dataset.json`
- `data/dataset.yaml`
- `data/labels.txt`

当前导入结果为：

- 原始图片总数：`1053`
- 类别总数：`100`
- 训练集：`685`
- 验证集：`201`
- 测试集：`167`

## 数据含义

这是一份蘑菇物种分类数据集，不是已经标注好的“有毒 / 无毒”二分类数据集。

也就是说，当前模型学到的是“图片属于哪个蘑菇种类”，例如：

- `death_cap_amanita`
- `destroying_angel`
- `chanterelle`
- `almond_mushroom`

其中部分物种本身具有明确毒性，但当前标签字段是“物种名”，不是“毒性类别”。

## 导入方式

本项目通过下面命令从 Hugging Face 下载并落地到当前 `data/` 目录：

```bash
python import_hf_dataset.py
```

脚本会自动：

- 下载 `Racso777/Mushroom_Dataset`
- 按 `70% / 20% / 10%` 切分为 `train / val / test`
- 生成 `labels.txt`
- 生成 `dataset.yaml`
- 更新项目配置 `configs/poisonous_mushroom_project.yaml`

