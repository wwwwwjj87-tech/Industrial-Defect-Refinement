# PyCharm 使用说明

解压后用 File → Open 打开包含 README.md 的目录。先运行 verify_package.py 和 run_results.py，二者只需 Python 标准库。后者从归档统计重算指标。安装 requirements.txt 后可运行 run_statistics.py、plot_results.py。

## 从原图训练

在 PyCharm 终端进入项目根目录，使用 Python 3.11 以上和 CUDA 版 PyTorch，先安装训练依赖。以下是路径示例，请替换成实际解压目录。

```shell
python -m pip install -r requirements-training.txt
python train.py "D:/data/MagneticTile" --dataset mt --smoke
python train.py "D:/data/KolektorSDD" --dataset ksdd1 --fold 0 --smoke
python train.py "D:/data/KolektorSDD2" --dataset ksdd2 --smoke
```

去掉 --smoke 才会跑正式实验。KSDD1 改用 --fold all 顺序跑完三折并汇总。每个数据集或折分别训练上游、构建特征库、训练下游并锁定开发集门限，最后评估。默认输出在 generated/ 下。重复相同命令续跑，换数据或配置时用 --name 指定新任务名。首次可能下载 ImageNet 预训练骨干。全量实验建议使用 L4 级别显卡，显存和磁盘需求比短测试高。

## 代码导航

- train.py 负责数据集、折和输出目录，detectors/splits.py 读取划分并汇总三折。
- detectors/run.py 的 train_ssn、bank、train_ref、evaluate 分别负责监督上游、PatchCore 特征库、精修训练和测试。detectors/supervised.py 提供上游训练数据与损失。
- models/ 下包含 R1、Tiny U-Net 和门控示例。inference.py 使用训练后的模型与锁定门限。
- check_splits.py 独立核对磁瓦和 KSDD1 的标注，不参与训练。磁瓦缺陷类别下有四张空掩膜，沿用原实验按掩膜判定。
- 小样本检查只验证运行链路。当前没有完成正式全量重训核对。模型权重未打包。

## V3 辅助实验

先在 PyCharm 右键运行 check_controls.py。无需训练或 GPU。输出 generated/control_scores.csv 和 control_seeds.csv，覆盖 45 组归档结果。workpiece_ci.py 用 NumPy 核对 KSDD1 按工件分折抽样的区间。run_statistics.py 核对 S8、S12、S13。

从原图重跑时先看 REPRODUCE.md。KSDD1 的路径下应直接有 kos01 等目录，磁瓦路径下直接有 MT_Free 等目录。PNI 需要外置官方源码及其自带的 refinement/timm，SAM 需要官方 ViT-B 权重。相关版本和链接见英文说明。PPAC 与 PAC 已保留授权文件，其中 PAC 包含非商业使用及相同方式共享条件。

以下命令只打印执行计划。替换五个路径后，把 plan 改成 smoke 做小样本验证，改成 full 才启动完整训练。

```shell
python run_study.py --mt "D:/data/MT" --ksdd1 "D:/data/KolektorSDD" --ksdd2 "D:/data/KolektorSDD2" --pni-source "D:/external/PNI_anomaly_detection" --sam-weight "D:/external/sam_vit_b_01ec64.pth" --mode plan
```

- auxiliary.py 调用磁瓦及 KSDD1 已训练的上游与缓存，训练精修器并评估。PNI 按原文只评开发集。controls/heads.py 和 fit.py 是模型和训练代码，prompts.py 从粗图自动生成 SAM 提示。
- patchcore_audit.py 在开发集上比较特征库比例。benchmark.py 实测磁瓦端到端耗时。summarize_controls.py 汇总新实验，各折按图像合并。
- 磁瓦主实验每四轮验证，精修使用第 300 轮上游模型。KSDD1 使用开发集选出的上游模型。请使用独立的 V4 目录，避免混用旧断点。
- 新训练的 R1_43 等使用主实验缓存。paired_R1 与磁瓦 paired_Unit、Tiny 使用单独重建的粗图，报警判定沿用本次主实验。KSDD1 配对对照为 paired_R1_43 与 Unit_43。历史结果复算读取归档数据，不依赖新训练。
- 磁瓦主计时和辅助计时分别输出 timing.csv 和 auxiliary_timing.csv。请在各自的基准内计算增量。
