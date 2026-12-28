# 无人机检测评测

[指标公式](../README.zh-CN.md#evaluation) · [协议 1.0.2](protocol.json) · [核心实现](standard_detection.py) · [示例数据](examples/demo.jsonl)

## 快速运行

在项目根目录使用 Python 3.9 或更高版本运行。

```bash
python -m pip install -r evaluation/requirements.txt
python -m evaluation predictions --input evaluation/examples/demo.jsonl --method demo --score-floor 0 --threshold 0.5 --output results/demo
```

每次运行指定一个新的输出目录。仅计算指标时可单独安装 NumPy，并在命令末尾加上 `--no-plot`。

## 使用自己的预测结果

将 `--input` 改为预测文件路径，`--method` 改为方法名。输入为 UTF-8 编码的 JSON Lines 文件，每行对应一帧。以下是示例的第一帧。

```json
{"sequence":"demo","frame_id":1,"image_size":[480,640],"evaluated":true,"post_nms":true,"gt_centers":[[100,80]],"boxes":[[99,79,101,81],[103,79,105,81]],"scores":[0.95,0.8]}
```

| 字段 | 含义 |
| --- | --- |
| `sequence`、`frame_id` | 序列名和帧编号，组合唯一 |
| `image_size` | 原图的高度和宽度，顺序为 `[H,W]` |
| `evaluated` | 已标注帧填 `true`，未标注帧填 `false` |
| `gt_centers` | 真实目标中心列表，每个中心为原图坐标 `[x,y]`。已标注的无目标帧填 `[]` |
| `post_nms` | 参与评测的帧填 `true`，输入单类别、完成解码和非极大值抑制的结果 |
| `boxes`、`scores` | 原图像素坐标 `[x1,y1,x2,y2]` 和一一对应的置信度，范围为 0 到 1。无预测时两项均填 `[]` |
| `scopes` | 可选分组名列表，例如 `["night"]`。所有已标注帧自动加入 `all` |

`--threshold` 指定报告检测率和虚警率的工作点，默认 0.5。AUC 遍历保留预测的全部不同分数。`--score-floor` 记录模型导出候选框时采用的最低分数。比较不同方法时，应使用相同的导出下限。可以用 `--expect-frames` 和 `--expect-gt` 核对标注帧和真实目标实例的总数。

## 核对示例

| 帧 | 真实目标 | TP | FP | FN | 阈值为 0.5 时的匹配结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | 1 | 1 | 0 | 两框对应同一目标，高分框匹配，重复框计入虚警 |
| 2 | 2 | 1 | 0 | 1 | 得分 0.35 的框低于阈值 |
| 3 | 1 | 1 | 0 | 0 | 中心距离恰好为 5 像素，匹配成功 |
| 4 | 0 | 0 | 0 | 0 | 标注为空，得分 0.30 的框低于阈值，该帧计入分母 |

检测率为 3/4，虚警率为 1/4 FP/frame。阈值继续降低时，第二帧的另一个目标也被检出。FROC 曲线上，虚警率从 0 到 0.25 对应的检测率为 0.5，从 0.25 到 1 对应的检测率为 1，因此 AUC 为 $0.25\times 0.5+0.75\times 1=0.875$。

## Python 接口

```python
import json
from pathlib import Path
from evaluation import Evaluator

evaluator = Evaluator(threshold=0.5)
with Path("evaluation/examples/demo.jsonl").open(encoding="utf-8") as frames:
    for line in frames:
        frame = json.loads(line)
        evaluator.add_frame(
            frame["sequence"], frame["frame_id"], frame["boxes"],
            frame["scores"], frame["gt_centers"], evaluated=frame["evaluated"],
        )
summary = evaluator.finish()["all"]["summary"]
print(summary["pd"], summary["fa"], summary["auc"])
```

## 输出文件

- `summary.csv` 按方法和分组汇总帧数、目标数、TP、FP、FN、检测率、虚警率及 AUC。
- `method00_scope00_roc.csv` 记录每个真实分数阈值的结果。`curves.npz` 还包含积分使用的边界点。
- `scope00_roc.png` 和 `scope00_roc.svg` 展示 FROC 曲线。
- `results.json` 和 `protocol.json` 记录输入信息、运行配置和评测协议。

## 运行测试

```bash
python -m unittest discover -s evaluation/tests -v
```
