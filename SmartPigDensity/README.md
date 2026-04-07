# 智能养猪-猪密度检测

这是一个基于 `PaddlePaddle` 和 `PaddleDetection` 的猪只检测与密度评估项目。项目面向猪舍场景，对图像中的猪只进行目标检测，并输出：

- 猪只检测框
- 单张图片中的猪只数量
- 每百万像素猪只密度
- 检测框覆盖率
- 拥挤等级 `low / medium / high`

当前项目已经统一切换到飞桨 GPU 路线，不再使用 `Ultralytics` 或 `torch`。

## 技术路线

- 深度学习框架：`PaddlePaddle`
- 检测工具链：`PaddleDetection`
- 推荐检测模型方向：`PP-YOLOE`

参考来源：
- <https://github.com/PaddlePaddle/PaddleDetection>

## 1. 数据集

本项目默认使用 Hugging Face 上公开发布的 `jonaden/pig-detection-and-tracking` 数据集中的检测子集。

- 数据集页面：<https://huggingface.co/datasets/jonaden/pig-detection-and-tracking>
- 许可证：`CC-BY-4.0`
- 使用文件：
  - `detection/PigDetect.zip`
  - `detection/coco_annotations/train.json`
  - `detection/coco_annotations/val.json`
  - `detection/coco_annotations/test.json`

## 2. 依赖安装

先安装飞桨。CPU 示例：

```bash
pip install paddlepaddle
```

GPU 版本请按飞桨官网与你本机 CUDA 版本对应安装。

再安装项目依赖：

```bash
pip install -r requirements.txt
```

当前项目已经内置本地 PaddleDetection：

```text
C:\Users\ZZH\PycharmProjects\SmartPigDensity\third_party\PaddleDetection
```

## 3. 准备数据集

首次执行会下载检测子集、解压图片，并整理为 PaddleDetection 更容易接入的 COCO 风格目录：

```bash
python prepare_dataset.py --output_dir data
```

生成目录结构：

```text
data/
├── annotations/
│   ├── train.json
│   ├── val.json
│   └── test.json
├── images/
└── raw/
```

同时会生成项目级配置：

```text
configs/pig_density_project.yaml
```

## 4. 训练

当前默认已经指向项目内真实路径，直接运行即可：

```bash
python train.py
```

默认会使用：

- 项目内 `third_party/PaddleDetection`
- 本项目配置 [pig_ppyoloe_crn_s.yml](C:/Users/ZZH/PycharmProjects/SmartPigDensity/configs/pig_ppyoloe_crn_s.yml)
- `gpu:0`

## 5. 推理与密度评估

单张图片推理：

```bash
python predict.py --weights output/pig_ppyoloe_crn_s/model_final.pdparams --image demo.jpg --save-results
```

图片目录推理：

```bash
python predict.py --weights output/pig_ppyoloe_crn_s/model_final.pdparams --image-dir demo_images
```

当启用 `--save-results` 且输入为单张图片时，脚本会尝试读取 PaddleDetection 导出的 `bbox.json`，并计算：

- `pig_count`
- `count_density_per_megapixel`
- `box_coverage_ratio`
- `density_level`

密度等级规则：

- `box_coverage_ratio < 0.08`：`low`
- `0.08 <= box_coverage_ratio < 0.18`：`medium`
- `box_coverage_ratio >= 0.18`：`high`

## 6. 项目结构

```text
SmartPigDensity/
├── configs/
│   ├── pig_coco_detection.yml
│   ├── pig_density_project.yaml
│   └── pig_ppyoloe_crn_s.yml
├── data/
├── third_party/
│   └── PaddleDetection/
├── DATASET_SOURCE.md
├── prepare_dataset.py
├── train.py
├── predict.py
├── requirements.txt
└── 实验手册.md
```

## 7. 说明

- 当前项目已切换为飞桨路线，且已将 `PaddleDetection` 收进项目内，便于单项目打包。
- 你当前环境中的 `paddle` 是 GPU 版，但旧项目原来使用的 `torch` 是 CPU 版，这就是之前 `device=0` 报错的原因。
- 项目已加入 `numpy 2.x` 兼容补丁，避免 PaddleDetection 依赖在导入阶段报错。
