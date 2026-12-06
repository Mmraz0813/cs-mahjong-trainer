# 长沙麻将训练器 (`cs_mahjong_trainer`)

基于《长沙麻将规则规格书 v1.0》构建的高速麻将规则引擎、白盒牌效/EV 启蒙引擎、长沙麻将专用神经网络、Colab GPU 5 级 AI 训练流水线与交互式 Web 私人教练牌桌。

## 全部 4 期模块（均已完成并通过验收）

- **Phase 1**：确定性 v1.0 规则引擎 + 物理牌墙叠数摇骰翻牌 + Numba 五路径向听/胡牌判定 + 黄金规则测试集。
- **Phase 2**：白盒五路牌效与 EV 启蒙引擎（`ShantenEVAgent`）+ 零信息泄露人类记忆窗口编码器（`ObservationEncoder`）+ 多进程 SL 棋谱生成器。
- **Phase 3**：长沙麻将专用神经网络（`ChangshaMahjongNet`）+ 6 倍花色置换增广 + 温度退火自博弈 PPO + 一次训练自动产出 5 级 AI（菜鸟/普通/中等/高手/大师）+ Elo 天梯定级赛 + Colab Pro Notebook。
- **Phase 4**：私人 AI 教练分析与中文解说引擎（`CoachAnalyzer`）+ 四大类何切题库（`DrillGenerator`）+ FastAPI 后端与玉翠紫檀交互式 Web 牌桌（`trainer_app/`）。

## 在 Mac Mini 启动本地训练器 Web 牌桌

```bash
# 1. （可选）将 Colab 训好的 checkpoints/sl/*.pt 与 checkpoints/rl/*.pt 放入项目根目录的 checkpoints/ 下
# 2. 启动训练器服务
PYTHONPATH=. .venv/bin/uvicorn trainer_app.server:app --host 127.0.0.1 --port 8765
```

## 运行全套自动化测试

```bash
.venv/bin/pytest -v tests/
```
