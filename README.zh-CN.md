# MagTouch-Curved-Static

[English](README.md) · [交互式误差分布图](https://googo2025.github.io/MagTouch-Curved-Static/) · [下载 v2.0.0](https://github.com/googo2025/MagTouch-Curved-Static/releases/tag/v2.0.0) · [复算指南](REPRODUCE.md)

用 17 个三轴 Hall 观测点的 51 路差分磁场，估计圆柱与半球表面**哪里受到触碰、沿法向压入多深**。本项目提供静态单点仿真数据、有限元与磁场计算程序、训练代码、模型和评测工具。

外半径 20 mm，内半径 14 mm。6 mm 硅胶层内嵌 155 片 Ø5 × 1 mm 磁体。内壁与刚性内芯理想粘合，底部环面固定。静态计算使用近不可压缩的超弹性材料模型。四档触压分别施加在 1,070 个位置，共 4,280 个状态。

## 快速复算

下载[主压缩包](https://github.com/googo2025/MagTouch-Curved-Static/releases/download/v2.0.0/MagTouch-Curved-Static-v2.0.0.zip)，解压后在项目根目录运行。以下命令使用 Python 3.11 和 Linux 环境。复算定位无需下载有限元分卷。

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python src/verify.py
python src/score.py my-tables
python src/run.py --full
```

`score.py` 用保存的预测生成评分表，`run.py --full` 重新运行理想磁场和自适应读出定位。主算法基于训练集的磁片运动建立磁场映射，在四个离散工况中搜索位置并估计压深。48 个神经网络用于对照。独立测试位置不参与拟合与选模。

## 独立测试

训练、开发、测试各有 820、100、150 个互不重叠的位置。测试集覆盖柱侧下段、柱侧中段、接缝柱侧、接缝球帽侧和球帽内部，每区 30 个位置。位置误差取参考表面上两点间的三维直线距离。压深按法向位移另行评价。

| 仿真条件 | 计入误差 / 计划数 | 位置均误 | P95 | 压深平均绝对误差 |
|---|---:|---:|---:|---:|
| 已知有触碰，理想磁场 | 600 / 600 | 0.243 mm | 0.862 mm | 3.49 µm |
| 自适应带噪读出 | 19,193 / 19,200 | 0.457 mm | 1.578 mm | 4.39 µm |

| 合力 | 高斯宽度 σ | 带噪定位数 / 总数 | 位置均误 | P95 |
|---:|---:|---:|---:|---:|
| 0.1 N | 0.5 mm | 4,793 / 4,800 | 0.939 mm | 3.793 mm |
| 0.4 N | 1.5 mm | 4,800 / 4,800 | 0.430 mm | 1.367 mm |
| 1 N | 3 mm | 4,800 / 4,800 | 0.244 mm | 0.923 mm |
| 3 N | 3 mm | 4,800 / 4,800 | 0.218 mm | 0.856 mm |

在 19,200 个带噪窗口中，7 个漏检，18,463 个检出且定位误差小于 2 mm，176 个定位误差大于 5 mm。同一位置的窗口共享部分读数，空间独立性按 150 个位置计算。轻触时的尾部误差最明显。[分区与分工况评分表](results/tables/scores.csv)保留各自的分母。

合力和高斯宽度是正向仿真的加载参数，σ 描述压力分布的宽度。主数据的实际法向位移约为 0.114–0.567 mm。四档工况无法代表连续载荷范围。噪声来自指定的条件模型，实物精度、长期漂移和动态触碰表现仍需实测。

## 文件与许可

- [data](data) 提供 4,280 个状态的磁场、坐标、法向、压深、磁片位姿和读出输入。[models](models) 提供主模型和对照模型。
- [forward](forward) 提供几何、网格、力学求解与磁场积分代码。[src](src) 提供训练和推理入口。[benchmarks](benchmarks) 提供对照数据。
- [有限元分卷索引](data/finite_state_index.json)含 135 卷的字节数及 SHA-256。可用 `python src/fetch_states.py raw --site training_lower_sidewall_01` 按位置下载一卷并提取所需的四个状态。
- [数据字典](DATA.md)说明单位和输入协议。[复算指南](REPRODUCE.md)列出从头训练、重新积分、求解与核对步骤。

代码使用 [MIT](LICENSE)。仿真数据、几何与网格、结果和权重使用 [CC BY 4.0](LICENSE-DATA.txt)。署名使用 **MagTouch-Curved-Static**，附[版本链接](https://github.com/googo2025/MagTouch-Curved-Static/releases/tag/v2.0.0)和[许可链接](https://creativecommons.org/licenses/by/4.0/)，修改后请说明改动。第三方依赖保留各自的许可。
