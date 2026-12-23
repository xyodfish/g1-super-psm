# G1 平地速度跟踪 · PSM + InstantTrack WM

独立入口 `instanttrack.psm.train`。训练目标为机体速度指令 vx、vy、wz 和自然行走。使用 29 自由度 G1、50 Hz 位置目标。直接复用 InstantTrack 的 Policy、Critic、WorldModel、ReplayBuffer、RunningNorm、状态序列化和 actor_objective，G1 策略和动力学从头训练。唯一预训练组件是冻结的 PSM 风格预测器。没有接入 X1 电机、X1 跟踪策略、真机链路或地形感知。

## 本机运行

从仓库根目录执行，先按 [中文说明](../README.zh-CN.md) 配置环境。开发时使用 Python 3.11、mjlab 1.6.0、torch 2.9.0+cu128、mujoco 3.11.0、mujoco-warp 3.11.0 和 warp-lang 1.16.0。恢复检查点时 mjlab 版本必须一致。

```bash
export PYTHONPATH="$PWD/src"
PY=python
```

训练和风格打分需要 `data/psm/g1.pth`，ONNX 回放可以跳过本段。请从[上游固定版本](https://github.com/simeon-ned/predictive-style-matching/tree/7b171f373eba0080a0fce569fbdf774d94f5fa1e/src/psm/predictor)取回，使用前核对上游许可。加载器验证 SHA-256 和参数形状。

```bash
mkdir -p data/psm
if [ ! -e data/psm/g1.pth ]; then
  f=$(mktemp data/psm/download.XXXXXX) &&
  curl -fL https://raw.githubusercontent.com/simeon-ned/predictive-style-matching/7b171f373eba0080a0fce569fbdf774d94f5fa1e/src/psm/predictor/weights/predictor.pth -o "$f" &&
  echo "3cc4467a795a299d07e1d6c59f8e05962c84da996e1151a382002b95e5b7e1e3  $f" | sha256sum -c - &&
  mv -n "$f" data/psm/g1.pth
fi
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "$PY" -m instanttrack.psm.train check
```

## 训练与续训

下列命令展示基线接口。默认 2048 环境、10000 轮，恢复本次 G1 改进版请参见文末。缩小规模时可下调 --envs、--wm-batch 和 --imag-batch。每个 run 使用新目录。不要加载旧混合方案或 X1 的检查点。

```bash
"$PY" -m instanttrack.psm.train train --device cuda:0 --run-dir logs/psm/g1_wm01
# 若要使用加速开关，在首次启动时按需附加 --compile --cuda-graph --bf16
# 例：从第 2000 轮接续到总计 10000 轮
"$PY" -m instanttrack.psm.train train --device cuda:0 --run-dir logs/psm/g1_wm02 \
  --checkpoint logs/psm/g1_wm01/iter_002000.pt --iterations 10000
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "$PY" -m instanttrack.psm.train eval \
  --checkpoint logs/psm/g1_wm01/iter_002000.pt
```

每个 run 有 config.json、metrics.jsonl，以及每 100 轮和结束时原子发布的编号检查点。g1-psm-shac-v1 存储最后已完成轮次、课程位置、网络和归一化统计、实时策略和 EMA 策略、三个 Adam 状态、Torch 随机状态及配置。恢复时核对 G1 XML、关节顺序、动作尺度、预测器、mjlab 版本和课程关键参数。环境和回放从新采样开始，续训不会逐帧复现原轨迹。非默认训练参数和加速开关按原 config.json 显式传入。

## 基线模式的数据流

1. task.py 的 G1 Flat 任务在 MuJoCo 中执行位置目标。93 维单帧观测依次为机身角速度 × 0.25、投影重力、关节位置相对默认值、关节速度 × 0.05、上次有界动作。Policy 接收最近 10 帧，最旧在前，重置时复制本回合首帧。独立目标编码器输入 vx、vy、wz 和相位正余弦，周期 0.76 s，静止时相位输入清零。传感器噪声也用于想象。采样时 3/4 环境在原始动作上附加探索噪声，标准差随 Actor 进度从 0.38 降到 0.12。基线模式的仿真、想象和评估同用 4 tanh(raw/4)。部署时由 offset + scale × 有界动作得到关节目标。执行 Actor 无需运行 WM、Critic 或 PSM。
2. learning.py 的 Replay 继承原版环形缓冲区，默认容量 256 个向量化时间步。每次启动先填 64 步，之后每轮增采 4 步。以最后 1/8 环境做留出验证。每步只存单帧传感器、风格特征和对应指令相位，按起点重建历史。xi 槽存双脚接触标签，仅作监督，动力学输入的上下文维度为零。重置和随机推扰当步及该窗口后续部分从 WM 损失中屏蔽，PSM 与 Actor 历史仅在真正重置时清空。
3. WorldModel 根据状态、当前和上次动作预测结构化残差及双足接触，混合腾空、左右单支撑和双支撑四个预测头。每轮默认 10 批、每批 2048 个八步开环窗口，输入记录动作，监督局部残差、多步累积状态误差及接触。前 500 轮只更新 WM，随后 50 轮额外拟合 Critic。第 551 轮才开始优化 Actor。WM 在后续阶段持续学习。
4. Actor 每轮从训练环境回放抽取 1024 个起点，固定每个起点的指令并推进相位。想象时每一步都重新计算策略动作。冻结动力学和价值网络参数，保留输入导数。对存活概率加权的折扣奖励和末端价值直接反向传播。Actor 唯一目标是最大化这段想象回报。仿真奖励仅用于诊断，仿真中的惩罚不会自动传入 Actor。
5. 想象奖励包含机身线角速度跟踪、直立、抬脚、关节限位、动作平滑、脚间距和风格等。可微 FK 计算踝位置，以接触概率加权的踝速度近似滑脚和落地冲击。软终止使用根高度和倾角。接触权重停止梯度。踝速代理不等于足底力，仿真中的精确自碰撞和冲击力未直接参与反传。
6. PSM 根据截至 t 的 25 帧髋膝、双踝相对骨盆位置及实测速度，结合恒定指令外推 0.3、0.6、0.9 s。只取预测的下一帧，和 t+1 的想象状态匹配。历史随想象更新，目标停止梯度。前进时匹配腰肩肘，降低肘权重，忽略腕部；后期加入步宽、骨盆倾角和根高度。历史不足、站立、纯侧移和后退时风格项为零，转弯时衰减。瞬时脚距近似上游平滑步宽。
7. Critic 在当前干净观测和目标上增加航向坐标系平面速度、世界系 z 角速度及根高度。用断开计算图的想象轨迹和 Actor 使用的相同轮初 Critic 快照构造 λ 回报，γ=0.99、λ=0.95，价值目标限制在 [−5,20]，默认拟合 5 轮。价值损失按存活概率加权。Critic 归一化统计只引入实际回放起点，拟合前一次性归一化。三个网络分别裁剪梯度并独立更新，Actor 在范数裁剪后按元素限于 ±0.1。

## 课程和加速

进度 p 为扣除 WM 和 Critic 预热后的 Actor 轮数。默认想象长度在 p=0、300、800、1600 分别为 5、8、16、32 步，受 --horizon 限制。PSM 权重在 p=300–1800 线性升至 1.6，步态项在 p=1400–2800 加入。指令范围在 p=200–2600 扩展至 vx ∈ [−0.55,1.5] m/s、vy ∈ [−0.55,0.55] m/s、wz ∈ [−1.25,1.25] rad/s，采样时 12% 站立，指令每 2.5–5 s 刷新。时域切换按轮次进行，验证误差只记录，不自动调整课程。

- 默认批量编码目标、合并所有想象步的 FK 和奖励、分块推理 PSM、批量计算 WM 多步误差。位置、旋转、线速度、角速度、关节位置、关节速度的误差标准差下限分别为 0.003、0.005、0.02、0.05、0.003、0.05。CUDA 路径使用 fused Adam、高精度模式的 FP32 矩阵乘法和原版 RunningNorm.no_sync。
- --compile 编译单步策略、动力学和 Critic 损失并开启原版逐元素旋转运算。--cuda-graph 使用设备端回放指针，预热 3 次后捕获 WM 抽样、损失和反传。梯度检查和 Adam 留在图外。--bf16 仅对框架 run_mlp 的矩阵计算启用混合精度。这三个选项默认关闭，本次 G1 续训均已启用。
- CUDA 默认 --overlap，--no-overlap 用于串行对照。主流管理 MuJoCo、快照、归一化和回放写入，另开 WM、Actor、Critic 三条流。每轮先复制网络和归一化缓冲区。WM 与 Actor 使用上轮结束时的回放。Actor 用冻结的 WM 和 Critic，Critic 在 Actor 前向完成后读取分离的轨迹，可与 Actor 反传重叠。仿真使用轮初策略，所有流汇合后再入库。新样本下轮可用。串行模式也遵守这套顺序。相比旧代码先采样、拟合 WM 再想象，有一轮延迟。
- 在 fused Adam 上通过 found_inf 跳过异常梯度对应的更新。汇合后若发现非有限指标则报错，不发布该轮检查点。若某些小批已更新，不会回滚进程内状态，恢复应使用上一个完整检查点。
- 默认 --pi-ema 0.995，平均策略参数，直接同步最新观测及目标归一化统计。eval 使用 EMA，续训使用实时权重并恢复 EMA。旧 v1 检查点无 EMA 时从实时策略初始化。--pi-ema 0 可关闭平滑。
- X1 主循环绑定动作库和执行模型。G1 独立调度，未移植整段 Actor、采样和 Critic 更新的 CUDA Graph，也未移植 X1 专项微调。本次 G1 续训已启用多流并行，未单独测量各项加速比。

## 检查和诊断

- check 在 CPU 上用 G1 仿真检查异步超时、回放环绕、历史、FK、八步 WM 损失、32 步想象反传、Critic 目标和临时检查点读回。原版 WM 输出层初始为零。另用隔离副本的非零输出头，在固定输入和噪声下比较开关 PSM 的梯度差 probe_style_grad，仅验证导数路径。全程无优化器更新。
- eval 连续执行慢走、快走、转弯、侧移、倒退、停车，每段 3 s。关闭探索、推扰及显式传感器噪声，保留指令切换瞬态。vx_rmse、vy_rmse 使用航向坐标系，yaw_rmse 使用世界系 z 角速度。结合 falls、valid_steps、双支撑和腾空比例、触地频率及肩部摆动 RMS 评估。仿真 reward 与 imag_return 的奖励项和累计时域不同，不能直接相减。
- q_rmse、v_rmse 分别是验证窗口末端的关节和根线速度误差。valid_windows 统计完整有效窗口。想象长度超过 WM 拟合窗口后，每 25 轮额外记录同等长度的留出开环误差 long_q_rmse、long_v_rmse。若 imag_return 持续上升而仿真跟踪变差，应检查模型漂移、接触切换、真实跌倒和动作幅度。短窗误差小不能保证动作导数准确。

- metrics.jsonl 中 it_per_s 取同阶段最近 100 轮的墙钟速度，包含前次日志及检查点 I/O。达到最终时域且风格已启用，积累 50 个间隔后才输出 eta_minutes。默认首次约在第 2200 轮。估算只针对指定总轮数，不判断收敛。

## G1 步态续训、筛选和独立回放

> 以下记录了训练过程中的历史路径和实验参数。仓库只包含 10900、11300 两版发布权重，不包含中间实验目录。复现公开版本请用文末的续训命令和 [展示脚本](../tools/showcase.py)。

主线 g1_wm01 从零训练 10000 轮，另从它的第 1600 轮恢复，在 1024 个环境下启用 `--stride-weight 1 --wm-steps 6 --wm-batch 768 --imag-batch 512` 训练至第 4000 轮（g1_stride01）。然后从这份检查点保留上述参数并加 `--sole-tracking` 至第 7500 轮（g1_sole01）。三个目录各自的 config.json 保存实际参数。迭代编号包含恢复之前的轮数。两项新开关默认关闭。

- stride_weight 在想象轨迹中约束踝部抬高、前后间距、支撑脚水平速度、冲击与动作变化，并在真实回放起点对髋、膝和肩部动作施加随相位变化的软约束。
- sole_tracking 利用 FK 和 G1 脚底中央碰撞胶囊两端估算最低点，惩罚摆动期高度不足，同时增加平面速度误差的平滑惩罚。评测时使用每只脚全部 7 个胶囊测量离地高度。两项都只在训练时生效。推理仍由同一个策略输出 29 个目标。
- deploy 默认取 EMA。选中 actor 时导出及复评均需加 `--live`。训练入口的 eval 优先加载 EMA。筛选每个检查点时分别调用 deploy.screen，向对应运行目录的 screen.jsonl 追加一行 JSON，包含整组试次。ranking 读取这些文件，剔除跌倒样本，再对入围权重换三个初始相位复测。已完成的记录会跳过。每次更换测试内容应使用新的输出文件。

在仓库根目录可按下列方式复现导出和渲染，OUT 需为新目录。先设置 PT 指向选中的完整训练检查点。激活原版环境并设置 PYTHONPATH 后执行。

```bash
PY=python
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
"$PY" -m instanttrack.psm.deploy "$PT" --live --export "$OUT"
"$PY" -m instanttrack.psm.replay --directory "$OUT"
"$PY" -m instanttrack.psm.render "$OUT"
```

部署目录中的 replay.py 可单独运行，只依赖匹配版本的 MuJoCo、NumPy、ONNX Runtime。导出的 g1.mjb 为 MuJoCo 编译模型，需与导出时的 MuJoCo 版本相同。视频直接使用 trajectory.npz 的仿真位姿，每个控制周期一帧。仅相机跟随位置和仪表读数有平滑处理。

## G1 自然步态续训与导出

本机在 mjlab 1.6.0 上从 `g1_wm01/iter_001600.pt` 恢复。主分支依次从 g1_nat1 第 3600 轮、g1_nat3 第 4000 轮、g1_nat4 第 4700 轮、g1_nat5 第 5200 轮、g1_nat6 第 5600 轮、g1_nat7 第 6100 轮、g1_nat8 第 6200 轮切出新实验。g1_nat9 与 g1_nat10 是从同一份 g1_nat8 实时检查点起步的两个平行实验，分别对应 soft-landing 和 joint-smoothness。g1_nat2 是从旧步幅分支第 2500 轮恢复的独立对照。每次都恢复实时 Actor、EMA、Critic、WM、归一化和优化器状态，重新填充 64 步回放。下一段从检查点中的实时参数继续优化，EMA 只作候选策略。主循环保留世界模型、想象轨迹反传和上文的多流加速机制。

- `--natural` 启用 natural-v1。左右镜像共享一套策略，交换支撑腿时相位偏移半周期。策略内部屏蔽腕部反馈，按关节设置残差幅度和中心。踝横滚位置目标限制在约 ±11.6°。实际关节角和承重足姿态另外用物理仿真检查。PSM 跟踪包括腰、肩肘、双腕和足部姿态。想象奖励用每脚 7 个胶囊的端点估计足底高度，约束接触点运动、支撑倾斜、机械功率与关节限位裕量。附加损失约束原始网络输出的饱和程度和起点的髋膝肩肘动作。禁止与旧版 stride-weight 和 sole-tracking 混用。
- `--polish` 加强连续转向和平面速度误差，减少动作饱和，Actor 学习率改为 6e-5。
- `--extension` 依赖 polish。利用接触概率和相位加权惩罚持续屈膝，并约束根高度和双脚离地，Actor 学习率改为 3e-5。
- `--counter-swing` 依赖 extension。使用模型中的连杆位置、方向和转轴计算两腕在航向上的位置差。前进时软跟踪左右脚踝前后差的反向 0.74 倍，目标幅度最大 28 cm。脚踝目标停止梯度，避免单靠缩短步幅减小这项损失。训练中的接触来自原有 WM 接触头，载荷分布只在 MuJoCo 复测中计算。
- `--mean-tracking` 在 Actor 目标中增加一条想象轨迹内的平均速度误差。按预测存活概率加权，权重停止梯度。使用航向系前向、侧向速度与世界系 z 轴角速度，避免逐帧惩罚把正常步内波动和持续欠速混在一起。
- `--stop-practice` 将采样中的站立指令比例设为 20%。在真实回放起点前向速度超过 0.5 m/s 时，用 26% 概率将后续想象指令立即设为零，保留动量和历史。用约 0.28 s 的线性倒立摆时间常数估计前向恢复步需要的距离，增加落脚前伸和骨盆倾斜约束。这个估计只作为软奖励，没有改动部署指令或时序。
- `--soft-landing` 根据足底最低点到地面的距离，提前约束近地水平速度和向下超过 0.16 m/s 的速度分量。近地权重在 22 mm 处为 0.5，权重停止梯度，避免策略抬高脚底来减少惩罚。实际效果按 5 ms 子步的接触点速度和法向载荷核验。
- `--joint-smoothness` 在想象轨迹和真实起点约束 12 个腿部位置目标每周期超过 0.105 rad 的变化量与髋偏航过大的目标，在想象中惩罚大于 4.5 rad/s 的腿部关节速率。不对执行动作作二次滤波。
- 仅 natural-v1 改变推理接口的相位语义。每个控制周期先使用当前相位，再更新。周期 T = clip(1.12 − 0.29 × (hypot(vx,vy) + 0.30 × abs(wz)), 0.74, 1.12) 秒，相位增量为 2π × 0.02 / T。三维指令的二范数不超过 0.1 时输入相位正余弦均为零，内部时钟继续走。切换指令时不重置。回填历史的是 ONNX 的 action 输出，joint_target 已经是 rad。老检查点仍使用自身的 phase_step。

以下从已完成的第 6200 轮分支继续训练到指定总轮数。每次更换 run-dir。重新评估与导出旧分支时由检查点自动选择策略结构。导出实时策略加 `--live`，导出 EMA 则省略。

```bash
PY=python
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
"$PY" -m instanttrack.psm.train check --natural --polish --extension --counter-swing --mean-tracking --stop-practice --joint-smoothness
"$PY" -m instanttrack.psm.train train --device cuda:0 --envs 1024 \
  --checkpoint logs/psm/g1_nat8/iter_006200.pt --run-dir logs/psm/g1_swing_new \
  --iterations 7000 --natural --polish --extension --counter-swing --mean-tracking --stop-practice --joint-smoothness \
  --wm-steps 7 --wm-window 8 --wm-batch 1024 --horizon 32 --imag-batch 640 \
  --pi-ema 0.995 --overlap --compile --cuda-graph --bf16
CUDA_VISIBLE_DEVICES="" "$PY" -m instanttrack.psm.assess logs/psm/g1_swing_new
# 指定 PT 和新的 OUT 后导出，默认使用 EMA
"$PY" -m instanttrack.psm.deploy "$PT" --export "$OUT"
"$PY" -m instanttrack.psm.replay --directory "$OUT"
"$PY" -m instanttrack.psm.render "$OUT" --view front
"$PY" -m instanttrack.psm.render "$OUT" --view side
```

assess 将每个检查点的实时和 EMA 策略分别跑一段 18 秒指令序列，复算 3600 个 5 ms 子步，检查全身限位、足缘受力、抬脚、腕部饱和与姿态。结果追加到 physical.jsonl。可用 `--watch` 跟随由启动脚本记录 Exit 的训练日志。仅通过这个筛查不足以证明跨相位稳定性。发布前再使用独立 ONNX 闭环复测。视频读同一条轨迹，不插帧、不修正关节位置。

### 6200 轮对照策略

发布目录为 `logs/psm/g1_natural_6200_actor`。使用 g1_nat8 第 6200 轮实时策略。导出时加 `--live`。复现选中分支的续训配置请参照发布包 README.md，用 `--natural --polish --extension --counter-swing --mean-tracking --stop-practice`。最后两组探究落地冲击的 soft-landing 和 joint-smoothness 未用于所选策略。上述第 6200 轮续训到第 7000 轮的命令展示的是 g1_nat10 关节平滑对照实验。最终选模依据和逐帧结果见发布目录的 index.html。快走触地瞬间滑速和法向载荷偏高，尚未通过硬件验证。

### 触地精度和落脚控制

从上述 6200 轮检查点恢复。以下从项目根目录运行，保持 1024 个仿真环境、WM 的 7 批 8 步序列、640 条 32 步想象轨迹、多流重叠、编译、CUDA Graph 和 BF16。GPU 在训练前应有足够空闲显存。每个阶段用独立目录，已有目录不能复用。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/src" MUJOCO_GL=egl
PY=python
REF=logs/psm/g1_natural_6200_actor/iter_006200.pt
FLAGS=(--natural --polish --extension --counter-swing --mean-tracking --stop-practice --contact-refine)
CUDA_VISIBLE_DEVICES="" "$PY" -m instanttrack.psm.train check "${FLAGS[@]}" --cycle-s 0.68
TRAIN=("$PY" -m instanttrack.psm.train train "${FLAGS[@]}" --device cuda:0 --envs 1024 --wm-only-iters 500 --wm-window 8 --wm-steps 7 --wm-batch 1024 --imag-batch 640 --horizon 32 --pi-ema 0.995 --overlap --compile --cuda-graph --bf16)
"${TRAIN[@]}" --checkpoint "$REF" --run-dir logs/psm/landing_a --iterations 7200 --load-warmup-until 6300 --rhythm 1.6
"${TRAIN[@]}" --checkpoint logs/psm/landing_a/iter_007200.pt --run-dir logs/psm/landing_b --iterations 8000 --cycle-s 0.68 --rhythm 0.85 --refine-lr 0.000012
```

新装载的子步力预测头使用独立 Adam 参数组。接触传感器按时间顺序提供双脚各 4 个 5 ms 子步的法向载荷。训练标签写进回放，不传进策略或状态转移模型。重置和外部推力所在的步不参加监督。原多步状态损失继续保留，另在单步训练中提高载荷突变和高载荷样本的权重，约束机体速度和双腿关节速度。拟合载荷时截断该辅助头对状态估计的梯度，优化策略时保留动作经过冻结模型的梯度。落脚几何通过足底接触候选点而非踝关节中心估计。

`--load-warmup-until` 使用绝对轮次，在该轮前后按原课程继续，预热时仅更新 WM 优化器。恢复后先用当前策略回填回放，未恢复旧回放内容或模拟器瞬时状态。`--cycle-s` 在训练、想象和回放使用同一完整步态周期，改变固定周期只在显式指定的接触续训中允许。`--landing-weight` 加强落地前减速，`--speed-lock` 增加步内速度和机身侧倾代价，`--brake-rollouts` 将四分之一采样环境用于随机步态相位下的走停切换。修改这些参数后应同时验证低速直行、转弯、侧移和跨相位急停。

可在上述 TRAIN 命令中指定 `--calibrate-from "$REF"`，并用 `--checkpoint` 指向已经选出的新策略检查点，保持该策略的周期和其他参数，使用新目录和更高的绝对轮次。整个阶段冻结实时策略、EMA、价值网络与它们的归一化。仿真采样按 1/2 旧策略、1/4 新 EMA、1/4 新实时策略分配，更新 WM 及其归一化。每次重新启动普通训练时去掉该选项。该阶段不会改变控制器本身。

部署时使用随 ONNX 导出的 `g1_psm.json` 和新版 `replay.py`。对于 natural-v1，如果存在 `cycle_s`，它优先于旧速度函数与 `phase_step`。相位从任意初值开始，每次推理后增加 2π × 0.02 / cycle_s，即使静止也保持时钟。指令范数不大于 0.1 时输入的两个相位特征置零。严禁对已经缩放成弧度的 joint_target 二次缩放。这里仅验证了平地仿真。

### 本轮交付

选中 `logs/psm/g1_touch3/iter_008000.pt` 的实时策略。用上文 TRAIN 数组从该检查点继续，额外参数为 `--iterations 8500 --cycle-s 0.68 --rhythm 0.85 --refine-lr 0.000012 --load-warmup-until 6300 --calibrate-from "$REF"`，设置新目录。完成校准后导出使用 `--live`。实际训练配置和发布物见 `logs/psm/g1_landing_8500_actor`，指标定义与局限见其中的 index.html。未选用 speed-lock、landing-weight 和 brake-rollouts 的实验分支。已验证标准路线的检查点升级、GPU 续训、WM 独立校准和 ONNX 回放。继续训练时注意在不同相位下额外测试高速急停，直接用最后一轮的策略可能跌倒。

### 从 8500 轮继续优化直行、初触与停车

从 `g1_landing_8500_actor/iter_008500.pt` 恢复。获选分支先经过 `g1_stride2` 的 9000 轮，再经 `g1_stride3` 的 9300 轮到 `g1_stride5` 的 9900 轮，使用 EMA。各阶段 iteration 是绝对值。原有多流、编译、BF16 和 CUDA Graph 开关不变。各阶段均从检查点恢复模型和优化器，再填充 64 行回放。后续冻结策略校准世界模型的轮次单独记载。

- `--stride-polish` 要求固定周期和停车练习。想象中增加直行样本和累计横向、航向误差代价，着地前减慢下落足底的切向速度，支撑中期鼓励伸膝。使用肩肘错相参考，停车低速时偏好双支撑。每次恢复时复制实时策略作为本阶段制动动作的参考。
- `--settle-stop` 对接近静止后的足部运动和悬空、后段剩余速度和倾角加大惩罚。零速切换仍保留平衡恢复空间。不要用总触地次数代替停车距离和速度误差。
- `--heading-gain 3.3 --brake-delta 0.5` 在采样与部署时加入指令处理。连续前向指令大于 0.15 m/s 且侧向、转向指令绝对值小于 0.001 时保持进入该段的航向，修正幅度限制在 ±0.24 rad/s。退出后释放航向。高速转零指令时，每个 20 ms 周期下调 0.5 m/s，前一有效指令不超过 0.5 时直接执行零指令。评估一直相对外部原始指令计分。
- 继续训练使用上文 TRAIN 数组，指定新的运行目录、更大的总轮数和本次交付的 PT。添加 `--cycle-s .68 --rhythm .85 --load-warmup-until 6300 --stride-polish 1.5 --speed-lock 1.15 --refine-lr .000005 --heading-gain 3.3 --brake-delta .5 --settle-stop --landing-weight .45 --save-every 50`。恢复时读取 actor 和 EMA 两套参数。发布的是 EMA，实时 actor 在部分测试中跌倒，勿直接用 `--live` 导出。
- 对带 course 的检查点，deploy 同时导出 `g1_control.onnx` 和 `g1_psm.onnx`。首选前者，输入 float32 的 history[B,10,93]、request[B,5] 和 memory[B,3]。request 依次为前向速度、侧向速度、转向角速度、相位弧度和当前机身航向弧度。每次重置时 memory 清零，此后每拍回填 next_memory。每个实例单独维护历史、时钟与记忆，按 50 Hz 运行。后者保留 history 和 goal 双输入，需在外部调用 `replay.CourseControl.goal` 做同样的预处理，不能重复修正。
- `python replay.py --integrated` 运行集成图。默认回放使用双输入策略和 Python 指令处理，与录像一致。两者独立闭环受数值舍入影响，单帧比对须使用相同历史及有效目标。仅验证 MuJoCo 平地，未验证传感器漂移、实物地面和硬件延迟。

交付目录为 `logs/psm/g1_stride_10200_ema`。冻结 9900 轮控制器，世界模型校准至 10400 轮，选出 10200 轮。导出用 `python -m instanttrack.psm.deploy logs/psm/g1_stride_10200_ema/iter_010200.pt --export "$OUT"`，OUT 为新目录。交付里的 training/stages/first 对应第 1、2 组，second 对应第 3 组，training/psm 对应第 4、5 组和校准。第 6 组增加上身平滑及末段制动代价，部分相位失稳，未选用。其差异单独保存在 training/stages/stride6.patch。

### 从 10200 轮优化起步、上身与脚踝

发布目录为 `logs/psm/g1_posture_10900_final`。控制器是第 4 组 10650 轮的 EMA。冻结控制器后继续拟合世界模型，选择 10900 轮。查看 index.html 可同步比较 10200 轮和本版，查看 training/configs 可核对每次实际运行的参数。主目录 config.json 记录校准配置及最终制动参数，原始训练参数见 training/configs/g1_postcal4.json。默认保留旧训练行为。

- `--posture-weight` 配合 `--stride-polish` 使用。想象时对初始水平速度小于 0.10 m/s 的状态增加前进指令。用骨盆航向投影躯干竖轴与左右足的前轴，惩罚后仰、侧倾、腰部扭转、侧向速度误差、足底侧倾和踝关节速度突变。正向行走时让两脚向外偏约 2°，侧行、转向时逐渐减弱。目标值不等于实测角度。制动时每 4 帧使用同一想象状态下的冻结策略动作约束腿腰偏差。
- 第 3 组从 10200 轮通过 `--start-from-ema` 初始化实时策略，并保留优化器状态。第 4 组从第 3 组 10400 轮正常恢复。两组都用 1024 个环境、7 次世界模型更新、8 步预测及 640 × 32 步可微想象，保留并行流、编译、BF16 和 CUDA Graph。校准时用 `--reference-ema` 指定参考策略来自旧版 EMA，只在使用 `--calibrate-from` 时有效。
- 需要继续优化发布的控制器时，使用前文 TRAIN 数组和下面的配置。选择空的新运行目录。首次从发布的 EMA 建立新分支时用一次 `--start-from-ema`，从该分支的中间轮正常恢复时去掉它。校准参数不用于策略训练。每次恢复需要回填回放，不保证完全重现原随机轨迹。

```bash
RELEASE=models/10900
"${TRAIN[@]}" --checkpoint "$RELEASE/iter_010900.pt" --run-dir logs/psm/g1_posture_next \
  --iterations 11200 --start-from-ema --cycle-s .68 --rhythm .85 --save-every 50 \
  --load-warmup-until 6300 --stride-polish 1.45 --speed-lock 1.45 --refine-lr .000004 \
  --heading-gain 3.3 --brake-delta .17 --brake-cutoff .25 --settle-stop --landing-weight 1.25 \
  --posture-weight 1.05 --brake-rollouts
```

单独导出发布模型时用 `python -m instanttrack.psm.deploy "$RELEASE/iter_010900.pt" --export "$OUT"`，OUT 为新目录。默认导出 EMA。使用带航向反馈的 `g1_control.onnx`，接口与上一版相同。高速切换至零指令时，上一拍前向指令高于 0.25 m/s 就减去 0.17 m/s，否则直接进入零指令。制动参数与权重配套使用。同一新策略换回旧版 0.5 的设置，在 1.15 m/s 急停试验中出现跌倒。仅验证 MuJoCo 平地仿真。

### 从 10900 轮优化质心、回摆和冲击

发布目录为 `logs/psm/g1_balance_11300_final`。训练从 `g1_posture_10900_final/iter_010900.pt` 恢复，第五组训练到 11500 轮，选取 11150 轮 EMA。该阶段使用 0.66 秒相位周期。随后用 MuJoCo 检查多组部署参数，选定周期 0.68 秒、正向增益 0.97。急停时，如果上一有效指令大于 0.15 m/s，则将其减去 0.075 m/s 并将结果限制在 0 至 0.48 m/s，否则直接归零。控制周期为 20 ms。使用集成图时由图内处理，不能在外部再乘增益或重复减速。

在 `--balance-weight` 非零时，训练使用 G1 连杆质量和惯性中心计算可微的全身质心，跟踪沿航向和侧向的质心速度，并约束上胸横移、腰部倾斜和踝部动作变化。左右足以相差 π 的相位生成离地、过渡和触地参考。对姿态的限制随高速指令减弱，落地载荷突增和近地下降速度项在减速期仍生效。世界模型以 4 个物理子步的载荷监督训练。部署图只含策略及指令处理。

冻结所选策略后，通过 `--calibrate-from` 和 `--reference-ema` 同时采集上版与新策略的仿真轨迹，另训练世界模型 400 轮。基于两条轨迹的单步触地载荷 RMSE 选出 11300 轮。使用 `--start-from-ema` 仅在从发布 EMA 创建策略微调分支时启用。正常断点恢复不需要复制 EMA。下方命令在 Bash 中执行，输出路径必须尚未创建。恢复时重新采样回放，不保证随机轨迹逐帧重复。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/src" MUJOCO_GL=egl
PY=python
FLAGS=(--natural --polish --extension --counter-swing --mean-tracking --stop-practice --contact-refine)
TRAIN=("$PY" -m instanttrack.psm.train train "${FLAGS[@]}" --device cuda:0 --envs 1024 --wm-only-iters 500 --wm-window 8 --wm-steps 7 --wm-batch 1024 --imag-batch 640 --horizon 32 --pi-ema 0.995 --overlap --compile --cuda-graph --bf16)
RELEASE=models/11300
"${TRAIN[@]}" --checkpoint "$RELEASE/iter_011300.pt" --run-dir logs/psm/g1_balance_next \
  --iterations 11600 --start-from-ema --cycle-s .68 --rhythm .85 --save-every 50 \
  --load-warmup-until 6300 --stride-polish 1.45 --speed-lock 1.6 --refine-lr .000003 \
  --heading-gain 3.3 --forward-gain .97 --brake-delta .075 --brake-cutoff .15 --brake-cap .48 \
  --settle-stop --landing-weight 2.15 --posture-weight 1.05 --balance-weight .82 --brake-rollouts
```

导出使用 `"$PY" -m instanttrack.psm.deploy "$RELEASE/iter_011300.pt" --export "$OUT"`，OUT 应为全新目录。回放已发布的控制器请运行 `python tools/showcase.py --version 11300`。要检查刚导出的模型，可运行 `python -m instanttrack.psm.replay --directory "$OUT" --integrated`。任务仍限 G1 平地 MuJoCo，尚未做实机验证。
