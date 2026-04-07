# 数据来源说明

本项目使用的猪只检测数据集来源于 Hugging Face：

- 名称：`jonaden/pig-detection-and-tracking`
- 页面：<https://huggingface.co/datasets/jonaden/pig-detection-and-tracking>
- 许可证：`CC-BY-4.0`

本项目只使用其中的检测子集：

- `detection/PigDetect.zip`
- `detection/coco_annotations/train.json`
- `detection/coco_annotations/val.json`
- `detection/coco_annotations/test.json`

根据数据集页面说明：

- `PigDetect.zip` 包含 `2931` 张 JPEG 图像
- 图像来自 `31` 个不同的常规猪舍环境
- 标注文件为 COCO 检测格式

## 与当前项目的关系

当前项目已切换到 `PaddlePaddle + PaddleDetection` 路线，因此这里不再把数据转换成 YOLO 标注格式，而是直接保留并使用 COCO 风格检测标注，更适合接入 PaddleDetection。

## 项目内依赖位置

为便于单项目打包和迁移，当前项目已经将 PaddleDetection 收录在：

```text
C:\Users\ZZH\PycharmProjects\SmartPigDensity\third_party\PaddleDetection
```

## 参考来源

- 数据集页面：<https://huggingface.co/datasets/jonaden/pig-detection-and-tracking>
- PaddleDetection 官方仓库：<https://github.com/PaddlePaddle/PaddleDetection>
