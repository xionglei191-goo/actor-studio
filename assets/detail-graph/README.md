# 局部皮肤图形变

模型接收工作台已有的 51 个连续面部通道、上一时刻通道和两次采样间隔，输出固定皮肤引导点的三维位移。单位为米，坐标系与 GLB 中的 `DH_Skin` 相同。位移叠加到已有 morph 与骨骼动画上。

## 在浏览器调用

```js
import { loadDetailGraph, bindDetailGraph, decodeDetailGraph } from '/assets/detail-graph/decoder.mjs';

const model = await loadDetailGraph('/assets/detail-graph/');
const skin = bindDetailGraph(gltf.scene, model);
skin.apply(face51, { previous: lastFace51, dt: 1 / 60 });
const guideDeltas = decodeDetailGraph(model, face51, { previous: lastFace51, dt: 1 / 60 });
skin.reset();
```

`guideDeltas` 每三个浮点数对应一个引导点。它在 GLB 中的顶点索引可通过 `model.arrays.guideVertexIds` 查询。`skin.apply` 按网格表面距离加权更新周围顶点，并根据中性面与局部位移计算一阶法线修正。现有法线 morph 与骨骼仍由 Three.js 计算。绑定时核对皮肤名称、顶点数、索引数、相对 morph 和几何指纹。持有原始 GLB 字节时可以用 `verifyDetailAsset(arrayBuffer, model)` 核对完整 SHA-256。

## 生成和验证

在 `actor-studio` 目录运行以下命令。训练采用本机 CPU。

```powershell
.\.env\Scripts\python.exe training\detail_graph.py
node evidence\detail-graph-check.mjs
```

编辑头发或材质后，`training/detail_graph.py --refresh-asset` 可逐项核对皮肤位置、索引和 51 组 morph 位移，再更新文件指纹。训练源发生变化时重新训练。随后用同一条 Node 命令更新运行时核验。

在 Python 进行推理可直接加载发布的参数。

```python
from runtime.detail_graph import LocalSkinDecoder

decoder = LocalSkinDecoder("assets/detail-graph")
residual_metres = decoder.decode(face51, previous=last_face51, dt=1 / 60)
```

训练输入为 `assets/detail/graph-source.npz`。训练程序按实际 GLB 的顶点与索引顺序核对该文件，沿网格连接建立细图及池化粗图。局部解码器学习图上的空间位移基以及动作、动作幅度和上一帧状态的组合系数。模型为每次动作连续计算系数；固定角色的精、粗图卷积可在发布时准确折叠成空间基，减少每帧计算。

几何监督来自实际网格上的合成弹性目标，包括多项 morph 叠加后的切向位移、相邻点间的位移变化和速度相关的短时滞后。近闭合时，先校正局部法平面，再沿两条移动边缘插值寻找相遇的位置，允许原本相对的两个组织点沿边滑开。上下唇的归属以张口时的网格位移校核。闭合测试在两条折线重叠的横向范围内比较每个折点处的纵向及深度距离。眼睑与整个角膜之间的连续面接触以及本人面部组织的运动，还需独立几何观测验证。

训练、验证、测试按同时激活的通道组合互斥划分。训练参数保存在 `trainable.npz`，节点、邻接、接触对保存在 `topology.npz`。浏览器只需读取 `model.json` 与 `weights.bin`。训练数据与测试目标均采用同一类合成先验，情绪表达和真人表演自然度需要单独测试。最新几何误差、闭合测量和样片时序统计见[训练报告](../../evidence/detail-graph.json)与[样片位移和闭唇对照图](../../evidence/detail-graph-motion.png)。模型与实际 GLB 的绑定、Python 与 JS 数值一致性、复位和 CPU 耗时见[运行时核验](../../evidence/detail-graph-runtime.json)。
