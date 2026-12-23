# DanMoE

带专家的 AI 掼蛋。从 [DanLM](https://github.com/dashidhy/DanLM) 演化而来：三个专家按双方已出牌数切换，参数量约为单模型的三倍，约 1200 万。训练在 M1 上完成。本仓库公开的是冻结推理档，不含训练过程、训练数据和 checkpoint。

下载后在自己电脑的 CPU 上推理。启动脚本会在本机打开网页，直接和 DanMoE 打 1v1，不连接作者的服务器。

![本地对局](docs/table.png)

## 怎么玩

需要 Python 3。第一次会安装 `numpy` 和 CPU 版 `onnxruntime`。

macOS 可双击 `play.command`。Windows 可双击 `play.bat`。也可以在仓库目录执行：

```bash
python3 -m pip install -r requirements.txt
python3 play.py
```

启动后会：

1. 用 CPU 加载三个专家模型
2. 在 `127.0.0.1` 打开本地网页
3. 自动打开浏览器

默认端口 `8765`。如果被占用，会自动改用后面的空闲端口。关掉启动窗口即停止。

完整核对：

```bash
python3 play.py --selfcheck
```

## 规则

两人改编掼蛋：两副牌去掉 54 张普通牌，双方各 27 张。大小王、级牌、逢人配、同花顺、进贡还贡都保留。从打 2 打到过 A。发牌在本地随机完成。

操作与牌桌：点选或横扫选牌，锁定组合，切换理牌，提示，本副记录。一副结束后可以看到未出完一方的剩牌。

## 模型

三个专家按已出牌数路由：

- 0–17 张：前段
- 18–35 张：中段
- 36–54 张：后段

本仓库权重对应冻结档 `AI_1v1.3.0001`，cycle 465，累计样本 1,396,944。冻结时 200 副考试胜率：v1 78.5%，v2 64%，v4 72.5%，v5 59.5%。

本地核对走完整重放和 ONNX 前向。`python3 play.py --selfcheck` 应对上 `models/golden.jsonl` 的 1409 手。

## 对手

仓库里同时放了可运行的规则对手，网页对局使用的是 DanMoE：

- **v0**：贪心庄家规则。先手出最小合法牌，跟牌出能压过的最小一手
- **v1 / v2 / v4 / v5**：规则 AI

v3 会读取对方手牌，这次不公开。

## 文件

```
play.py              本地启动：加载模型、提供网页和 /api/ai、打开浏览器
play.command         macOS 双击启动
play.bat             Windows 双击启动
web/index.html       1v1 牌桌
models/              三专家 ONNX、清单和 golden
guandan/             1v1 引擎、重放、编码和规则对手
docs/table.png       界面截图
```

## 许可

本项目从 DanLM 演化，并包含其编码实现。DanLM 使用 Apache License 2.0，并附加非商业限制。个人对局、学习和评估可以按该许可使用；商业使用需要另行取得授权。详见 `LICENSE` 与 `NOTICE`。
