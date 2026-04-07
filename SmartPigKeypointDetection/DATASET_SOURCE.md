# 数据来源说明

本项目当前不内置“自动下载即用”的猪只关键点公开数据集，而是面向你自己的猪只关键点标注数据工作。

这样设计是有意为之：我没有把一个来源不稳定或适配关系不明确的数据集硬塞进项目里，而是把工程链路先搭成稳定的飞桨版本，确保你后续接入真实数据时不需要再返工整套训练与推理流程。

## 官方依据

以下内容来自飞桨官方资料：

- PaddleDetection 是飞桨官方目标检测与关键点任务工具箱，支持关键点检测任务。
  - https://github.com/PaddlePaddle/PaddleDetection
- PaddleDetection 提供 `PP-TinyPose` 等关键点模型。
  - https://github.com/PaddlePaddle/PaddleDetection
- 官方通用数据准备文档说明了 COCO 风格数据组织方式。
  - https://paddledetection.readthedocs.io/tutorials/PrepareDataSet.html

## 工程推断

下面这点是基于官方能力做出的工程推断，而不是官方直接声称“提供现成猪只关键点数据集”：

- 既然 PaddleDetection 官方支持关键点检测训练与推理，并提供 PP-TinyPose 这类关键点模型，那么将其迁移到猪只关键点检测任务是可行的，只要你的数据集采用兼容的关键点标注格式并完成配置适配。

## 本项目推荐数据格式

推荐按 COCO 风格组织：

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

默认关键点定义：

1. nose
2. left_ear
3. right_ear
4. shoulder
5. back
6. tail_root

## 后续扩展

如果你后面确定了一个明确可用的猪只关键点公开数据集，或者你已经有一套标注文件，我可以继续把这个项目补成：

- 自动转换为 COCO 关键点标注
- 自动生成适配 PaddleDetection 的配置
- 自动启动训练和评估
