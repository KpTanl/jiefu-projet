# A 与 B 记录匹配

从两份人口登记表中找出指向同一人的记录。以完整的 B 表为参考库，在 A 表按行划分训练集和测试集，比较计数规则、人工加权、逻辑回归、嵌入特征和 Kev 级联判定。

## 本地环境

1. 在项目目录执行 `python -m pip install -r requirements.txt`，用同一 Python 环境打开 Jupyter Notebook。
2. 在 LM Studio 的 Discover 中搜索下表的仓库，下载对应的 GGUF 文件。在 Developer 中加载两个模型并启动本地服务。参考配置为 LM Studio 0.4.31 和 llama.cpp 2.89.0。
3. 仓库根目录已附带 `A.csv`、`B.csv`；缺少文件时，笔记本 1 也可从课程数据仓库在线读取。

| 模型仓库 | 文件 | 许可证 | 用途 |
| --- | --- | --- | --- |
| [infil00p/all-MiniLM-L6-v2-GGUF](https://huggingface.co/infil00p/all-MiniLM-L6-v2-GGUF) | `all-MiniLM-L6-v2-F16.gguf` | Apache-2.0 | [Embeddings](https://lmstudio.ai/docs/developer/openai-compat/embeddings) 生成 384 维向量，供语义近邻和 M4 复用 |
| [ggml-org/Kev-0.8B-GGUF](https://huggingface.co/ggml-org/Kev-0.8B-GGUF) | `Kev-0.8B-BF16.gguf` | Apache-2.0 | [System One](https://lmstudio.ai/docs/developer/jev-compat/systemone) 返回同人概率，供 M5 和输入格式实验使用 |

下载完成后，也可以从终端启动服务和加载模型。

```sh
lms server start --bind 127.0.0.1 --port 1234
lms load text-embedding-all-minilm-l6-v2
lms load kev-0.8b -c 4096
```

默认服务地址为 `http://127.0.0.1:1234/v1`，所有数据均在本地完成推理，符合个人数据保护要求（RGPD）。使用其他端口时设置环境变量 `LM_STUDIO_PORT`，启用认证时设置 `LM_API_TOKEN`。LM Studio 开启按需加载（JIT）时，`/v1/models` 会返回全部已下载模型；若本地存有同一模型的多个量化版本或自定义标识，需在启动内核前设置 `LM_STUDIO_EMBED_MODEL` 和 `LM_STUDIO_KEV_MODEL`（取值为 Developer 中显示的模型 ID）。

## 运行顺序

| 笔记本 | 依赖 | 内容 |
| --- | --- | --- |
| [1 · 准备与初筛](1-准备与初筛.ipynb) | 原始数据、MiniLM | 标准化、11 个初筛方案、语义 k-NN 与混合初筛 |
| [2 · 精筛与评估](2-精筛与评估.ipynb) | 1、Kev | 8 种判定方法、灰区校准、难样本、6 轮循环检验与全量匹配 |
| [3 · 训练集大小](3-训练集大小.ipynb) | 1、Kev | 6 档训练集规模，每档 5 个种子，同一种子共用测试集 |
| [4 · 输入格式对比](4-输入格式对比.ipynb) | 1、2、Kev | 300 对训练样本，文本和 JSON 交替运行 5 轮，比较 token 数、耗时和判别性能 |

首次运行或更换嵌入模型后，从笔记本 1 开始生成 `intermediate/` 中的数据。更换 Kev 模型后，重启内核并重新运行涉及 Kev 的实验，在各轮训练集上重新选择阈值。

笔记本 2 第 9 节在 `outputs/` 下生成全量清单 `matches.csv`、未匹配记录 `unmatched.csv` 和冲突配对 `conflicts.csv`。清单保留所有通过 M1b 门槛的配对，涉及一对多或多对一的记录单独标记。
