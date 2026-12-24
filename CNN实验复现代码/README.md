# T-A-MLP 论文修订稿实验复现代码

本项目对应 `CNN正文（1）.docx` 和 `CNN补充材料（1）.docx`。实验1采用自采轴承数据，实验2使用 Paderborn 轴承数据开展径向载荷及接触相关振动分析。项目只提供源码、配置、试件映射表及运行说明。实际结果、权重和缓存均由程序运行时生成。

## 1. 目录

```text
├── run.py                    统一运行入口
├── config/paper.json         论文参数、数据路径及实验设置
├── metadata/specimen_mapping.csv   已按实际采集顺序填写的轴承编号
├── requirements.txt
├── smoke_check.py            小规模功能检查
└── tam/
    ├── manifest.py           数据清单、三轮外层测试及内层验证划分
    ├── data.py               归一化、三域输入、干扰生成及磁盘缓存
    ├── models.py             T-A-MLP、消融模型、对比模型接口及本地实现
    ├── evolution.py          Alpha Evolution、等预算随机搜索、适应度
    ├── training.py           训练、验证选参、最终测试、错位与噪声实验、计时
    ├── physical.py           实测频谱、模型输入追溯及径向载荷分析
    └── report.py             表3–表9三轮统计汇总
```

## 2. 环境安装（Windows PowerShell）

论文环境为 Python 3.9、PyTorch 1.13.1 和 CUDA 11.7。使用 NVIDIA GPU 驱动支持的 CUDA 对应版本。下面在 D 盘建独立环境，包缓存和运行输出也置于 D 盘。若已有适用环境，可直接使用其 `python.exe`。

```powershell
cd 'D:\Desktop\CNN实验复现代码'
$env:CONDA_PKGS_DIRS = 'D:\conda_packages_tamlp'
& 'D:\conda\conda\Scripts\conda.exe' create --prefix 'D:\TAMLP_env' python=3.9 -y
$python = 'D:\TAMLP_env\python.exe'
& $python -m pip install --no-cache-dir torch==1.13.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
& $python -m pip install --no-cache-dir -r requirements.txt
& $python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
& $python smoke_check.py
```

CPU 环境可安装 `torch==1.13.1+cpu`（使用 PyTorch CPU wheel 索引）后安装其余依赖。CPU 全量训练很耗时；最终计时必须记录真实设备和软件版本。

## 3. 数据准备及试件编号

`config/paper.json` 中已填写本机数据根目录：

- 自采数据：`D:/Desktop/数据集/自采数据集`，五类文件夹 `comb、healthy、outer、ball、inner`，每类九种转速/制动设定。
- Paderborn：`D:/Desktop/数据集/Paderborn（KAT）/PU`，下设 K001–K006、KA01、KA03、KA04、KA05 等文件夹。

自采记录文件名包含时间戳，工况以实际目录名确定，数据文件头有 5 行。每条 CSV 由 10240 个采样点及至少四列振动信号构成，开始处理前会校验文件头和数据形状。根据作者确认的实际采集顺序，在每种故障类型和每种工况内按文件名时间戳排序，前60条记录映射为试件01，第61至120条记录映射为试件02，其余记录映射为试件03。共45组工况、8179条记录，映射已写入 `metadata/specimen_mapping.csv` 的 `specimen_id` 列。同一实物轴承在全部工况下使用统一编号，不同故障类型的编号相互独立。Excel 将 01 显示为 1 时可正常读取。

映射已填写，运行以下命令校验并生成数据划分清单：

```powershell
& $python run.py check
```

程序检查每个原始记录只出现一次，各类试件在九种工况下均有记录，生成三轮真实划分清单。目标工况固定 1800 r/min、50% 制动设定。每轮同一编号的五只轴承作为外层测试试件，其余十只的八种源工况用于开发，内层训练和验证试件互换；所有目标工况数据及外层测试试件的数据均排除在开发阶段。最终测试由被留出试件在目标工况下的数据组成。

若映射缺失、重复、覆盖不足或试件在不同数据分区重叠，程序会明确报错。原始数据不会被修改。Paderborn 实验和自采频谱图可以在填写映射之前独立运行。

## 4. 按论文顺序运行

所有命令默认在项目目录运行；`--output` 可指定新结果位置（必须放在子命令前），如 `& $python run.py --output 'D:\TAMLP_runs\run2' train ...`。缓存默认位于项目 `cache/`，建议预留足够磁盘空间。图像的灰度及频谱条带只存储一行并在读取时展开，CWT、原始归一化窗口采用 NumPy 磁盘映射，避免全数据同时驻留内存。

### 4.1 自采数据实测频谱与模型输入（正文 3.1.3，图5和图S2）

```powershell
& $python run.py spectra                         # 图5，不依赖试件映射
& $python run.py spectra --with-inputs --outer 1  # 图5 + 图S2，需要已确认的映射
```

在 1800 rpm、50% 制动设定下，从健康、外圈和内圈类名排序后选中间代表记录。计算 30 Hz 转频、BPFO 91.43 Hz 和 BPFI 148.57 Hz，利用原始幅值谱及 1–4.5 kHz 带通 Hilbert 包络谱绘图。图S2同一原始记录的 0.50–0.60 s 窗口画出三域输入；归一化来自指定外层轮次的源工况开发试件。输出 `outputs/self_spectra/Figure5.png`、`Figure5_peaks.csv`、`FigureS2.png`。峰值由实际计算得到。

### 4.2 对比实验（3.1.4，表3）

```powershell
& $python run.py train --device cuda --models T-A-MLP CNN-BiLSTM MSIFNM ResNet AlexNet DRHRML
& $python run.py tables
```

每种模型独立进行三轮外层试验。默认每轮利用两次内层验证的平均 Accuracy 从 50 组超参数中选择，随后仅使用该轮全部源工况开发试件训练最终模型，报告外层测试 Accuracy 和 Macro-F1 的均值及样本标准差。

### 4.3 模块消融、搜索策略比较和域消融（3.1.5，表4、表5、表6）

完整模型需要先完成训练，随后执行随机搜索及其他消融。随机搜索读取该轮完整模型保存的同一内层训练、验证特征和冻结 MLP 隐藏层参数；两种搜索初始种群一致，每轮均评价 5050 个候选解，适应度取 `1 - 两次内层验证平均准确率 + 0.01 × N/256`。每个候选在两个内层训练集分别只训练输入层 100 轮，再在对应验证集评分。保存预算 25%、50%、75%、100% 的历史最优值。训练参数选择与外层测试严格区分。

```powershell
& $python run.py train --device cuda --models T-A-MLP
& $python run.py train --device cuda --models T-MLP A-MLP MLP T-A-MLP-random
& $python run.py train --device cuda --models time-freq time-tf freq-tf
& $python run.py tables
```

Alpha 搜索宽度 64/128/256，种群 50、最大进化代数 100、α=0.8、θ=0.3，输入层权重和偏置范围 [-0.3,0.3]。位置编码底数采用公式(13)规定的 10000。按表 S1 的更新频率，MLP 每积累 5 个训练批次的梯度更新一次，轮末不足 5 个批次时使用已积累的梯度完成更新；候选输入层训练也遵循该规则。候选解训练使用冻结骨干网络预提取的内层训练特征，并在训练特征上使用 [0.9, 1.1] 随机缩放；内层验证特征不参与梯度更新。最终重拟合先安装选定候选，再在完整开发集联合训练100轮。模块消融中 T-MLP 关闭 Alpha，A-MLP 和 MLP 关闭 CNN–Transformer 融合；二域消融保留指定两个域。输出每轮 `search_history.csv`、`search_summary.json`、候选解、选参记录和外层测试结果；表5同时提供三轮的均值、标准差及搜索时间总和，方便根据论文的计时汇总口径填写。

### 4.4 同一窗口与跨窗口错位对照（3.1.5，表7）

```powershell
& $python run.py alignment --device cuda
& $python run.py tables
```

使用同一冻结 T-A-MLP 外层模型及同一测试数据。一条记录有 10 个窗口，同窗输入采用相同窗口索引；错位条件下频域与 Morlet 分支分别循环偏移 3 个和 6 个窗口。所有偏移都局限于相同 acquisition_id。

### 4.5 抗干扰实验（3.1.6，表8）

```powershell
& $python run.py noise --device cuda
& $python run.py tables
```

使用冻结外层模型，对每个原始测试 CSV 在预处理前分别添加高斯白噪声和模拟阻尼冲击干扰；SNR 为 0、10、20 dB。种子固定 42，同一记录及干扰类型在不同 SNR 下使用相同噪声形状、不同功率比例。每条原始记录产生 1–3 个冲击事件，各通道共享事件的起始时间、载频（1–4 kHz）和衰减时间（1–3 ms），按通道功率独立缩放至指定 SNR。归一化复用对应外层开发集统计，模型权重保持冻结。

### 4.6 GPU 和 CPU 计算性能（3.1.7，表9）

```powershell
& $python run.py benchmark --devices cuda cpu
& $python run.py tables
```

每轮、每种模型在指定设备按已选配置重新测量最终训练时间；同一冻结外层模型在两台设备上对相同测试数据计时。每轮使用固定种子从外层测试集无放回抽取 1024 个窗口，按索引顺序组成 32 批，每批 32 个窗口。各模型及设备复用相同窗口与批次顺序。FP32、CPU 单线程，预热 5 批。采样、预处理、输入传输和等待窗口时间不计入前向推理耗时。逐轮保存计时所用窗口索引，并记录训练时间（h）、每批推理时间（s）、总推理时间（s）、单样本摊销时间（s）和吞吐率（samples/s）。GPU 没有 CUDA 时程序明确报错；仅运行 CPU 使用 `--devices cpu`。

### 4.7 Paderborn 径向载荷实验（3.2，表10、表11、图6）

```powershell
& $python run.py experiment2
```

该实验无需训练故障诊断模型，也无需试件映射。10只轴承、两个载荷、每种20条记录，共400条。设置固定为 1500 rpm、0.7 N·m，径向载荷 400 / 1000 N。取前249600点（3.9 s），线性去趋势，计算 RMS；使用四阶 Butterworth 1–4.5 kHz 双向滤波、Hilbert包络及 Hann 窗频谱，BPFO 为76.36 Hz，按±2/4/6 Hz搜索基频及谐波，峰显著度阈值取相邻背景中值的3倍。每个轴承、每个载荷汇总20条记录的中位数。输出 `outputs/paderborn/Table11.csv`、逐记录指标、`Figure6.png`，表10的固定工况保存在 `settings.json`。

### 4.8 一次运行全部实验

完成映射及依赖安装后：

```powershell
& $python run.py all --device cuda
```

完整选参、3轮训练、13种模型/配置和5050候选搜索耗时较长。可以逐轮运行 `--rounds 1`、`--rounds 2`、`--rounds 3`，也可分别运行各实验。已完整完成且配置相同的模型轮次会自动跳过。中断后可重跑未完成轮次。`run.py tables` 只用已生成的三个外层结果汇总，不写入论文中既有数字。可根据实际输出的每轮结果核对表3–9。

## 5. 与原实现及论文的对应关系

本项目使用目前论文的实验协议，并参考作者本机 `CNN源代码/T-A-MLP.py` 和 `ycl.py` 的原网络、输入层掩码、冻结验证评分、预训练方法。以下实现细节在当前正文/补充材料中未给出全部原始源代码或数值，应以作者的实际实验代码及记录复核后用于正式复现实验：

- 原代码采用旧数据集及旧划分，原四/八通道 CNN 的时频分支设有独立编码器。本项目按表1单通道图像及正文共享 CNN 的描述，将共享 CNN 作用于每个通道图像，域内使用通道特征均值聚合。两域消融在没有 Morlet 域时以最后一个可用域作为 Cross-attention 的 Query；MLP/A-MLP 使用四通道经固定32点均值池化形成128维输入。这些消融细节须与原真实实现核对。
- Table S1 已确定的主要配置保存在 JSON；论文未完整列出50组候选的具体范围，默认网格采用5个学习率、5个训练 batch size、2个 L2 系数（50组）。可根据原实验记录直接修改 `config/paper.json`。参数筛选使用验证准确率，Alpha 适应度另包含宽度惩罚。
- Alpha 实现沿用作者原代码的两个 basis 更新分支、0.6路径权重及5个历史精英，并依据论文公式(5)采用直接适应度归一化权重。半距离修正后裁剪硬边界；表5规定的5050次完整候选评估包含50次初始评估和100代×50次子代评估。历史最优值单调不增，并按实际候选评价结果记录。每次完整候选评估包含两个内层训练过程（各100轮）及相应验证，因此实际搜索耗时需在本实现上重新测量。
- 频域使用逐通道对数谱的单图 min–max 映射；CWT使用 Morlet 尺度1–128及线性灰度映射、双线性缩放。旧代码以 viridis 绘图再转灰度，新论文描述未唯一确定灰度映射。输入层宽度通过掩码实现，模型预训练有效宽度128，最大宽度256。图S2采用每个域的第一通道显示；时域和频域实际输入四通道。
- 五个对比方法的原始训练源码没有出现在提供的修订稿和本机 `CNN源代码` 中。本项目的 CNN-BiLSTM、ResNet、AlexNet 为可运行的通用网络复现，MSIFNM 和 DRHRML 为本地多尺度及残差循环对照实现；它们的具体架构及已发表方法的完整训练机制需要与原实验核对。保留统一 `build(name,cfg)` 接口，可换入作者实际使用的对比实现。在替换之前，这些对比模型的结果只能用于本代码版本的比较实验，不能声称严格复现论文原表3/表9数值。所有结果都由真实运行计算产生。

## 6. 结果位置

| 论文内容 | 文件路径（相对于项目） |
|---|---|
| 三轮划分 | `outputs/outer1/partitions/` 等 |
| 表3、表4、表6 | `outputs/tables/Table3.csv` 等 |
| 表5 | `outputs/tables/Table5.csv` |
| 表7、表8 | `outputs/tables/Table7.csv`、`Table8.csv` |
| 表9 | `outputs/tables/Table9.csv` |
| 每轮分类预测与混淆矩阵 | `outputs/outer*/模型名/predictions.csv`、`metrics.json` |
| 表11、图6 | `outputs/paderborn/` |

运行 `smoke_check.py` 检查功能，不生成论文实验结果，也不需要读取真实映射。完整训练前务必确认 `specimen_mapping.csv` 的真实物理试件编号和已发表对比模型实现。

## 运行与校验

正式训练执行50组内层选参。预训练、每折候选评估和最终重拟合各自采用100轮预算。候选评估冻结除输入层以外的模块。最终重拟合从选定输入层开始，联合训练100轮。进化路径从种群有放回抽取矩阵行并直接获取对角元素，路径记忆系数为0.6，加权路径使用当前前5个候选。公式（6）反复应用至浮点精度，Adam更新后将搜索层投影到可行域。

表9的训练计时和前向计时统一使用32个样本一批，每轮保存32次原始前向耗时。汇总前核验硬件、窗口顺序、轮次、训练记录及各项计算。实际设备名称随结果保存。使用新输出目录，旧版本权重无法混用。

自采数据使用文件名末尾的14位时间戳排序，按类别和工况逐组核验前60、后60和其余记录的编号。工况以目录及映射表为准。导出的划分表包括采集时间、顺序和通道。

Paderborn 记录按标称64 kHz分析。筛查采用时间戳间隔中位数估计采样率，默认容差2%，记录时长容差0.1秒。record_metrics.csv 同时保存平均采样率、单位及单位是否存在。默认允许一致缺失的单位，填写 expected_unit 后执行严格匹配。

如有原始采集日志，将其放在 metadata/acquisition_log.csv，提供 path、class、speed、brake、specimen_id、channels、recording_run 列。channels 按 CSV 规则引用为 "1,2,3,4"。日志存在时自动逐条核对。
