# -*- coding: utf-8 -*-
"""DanLM 原版代码（vendor，零改动）+ 1v1 适配层。

- encoder.py / model.py：拷自 https://github.com/dashidhy/DanLM 的 linux/danlm/
  （社区纯 PyTorch 复现版，与官方 checkpoint strict 兼容）。
  **保持与上游逐字节一致**（含 license 声明），便于将来同步；不要在本地修改这两个文件。
- 权重 `dansformer_v1_best_eval.pt` 不入 git，从上游 ckpts/DanLM_v1/ 下载到
  本仓 ckpts/danlm/。**non-commercial license**：研究训练可用；商用/上架需授权，
  或届时用本套设施 from-scratch 重训。
- enc1v1.py：4人→2人 的唯一适配层（相对座位 %2 + rest 两位），其余编码语义
  与 DanLM 完全一致 —— 详见该文件头注释。
"""

try:
    from .model import Dansformer, DansformerConfig, load_dansformer  # noqa: F401
except ImportError:      # serve 侧只装 onnxruntime 无 torch，仅用编码层
    pass
