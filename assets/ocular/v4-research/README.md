# 眼周扫描素材核验

继续提升这位模特的眼睑，优先使用真实眼周的连续高度场。原参考图保留眼裂、眼线、眉眼距离、内外眦形状和肤色关系。v3 在半闭时，上睑中部形成平滑的桃色面。闭眼斜光下，眼窝出现了宽度较均匀的横带，近邻皮肤的纹理方向也过于相似。在供体的原始位移图中，眶下有成束的斜纹，上睑细褶、下睑缘和外眦的方向与密度各有差异。这种位置关系在一张整块眼周扫描里可以直接观察。[同机位 v3 半闭图](../../../evidence/eyelid-v3/front-half.png) · [闭眼斜光图](../../../evidence/eyelid-v3/macro-closed-right.png) · [扫描分区与位移预览](lee-perry-smith/periocular-regions.png)

## 可进入演示的 Lee Perry-Smith 扫描

扫描来自 Lee Perry-Smith / Infinite-Realities。Morgan McGuire 与 Guedis Cardenas 整理了原始材质，将原位移 TIFF 转为 16 位 PNG。原作者分发许可为 CC BY 3.0 Unported，可署名改编、分发和商用。对外发布衍生贴图时，应保留创作者、处理来源、许可链接以及本项目做过的裁剪、遮罩或重定向说明。[大学研究者整理的图形档案](https://casual-effects.com/g3d/data10/) · [原始下载](https://casual-effects.com/g3d/data10/research/model/lpshead/lpshead.zip) · [附包署名与许可](lee-perry-smith/Infinite-Scan_License.txt) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)

| 已实际取得的文件 | 尺寸与字节数 | 核验结果 |
| --- | --- | --- |
| 扫描原包 | 43,603,192 bytes | SHA-256 `cc683bb006de4c1770ffbf0ec6da64c02df0173398001013b3782814b6d619ca` |
| [原色图](lee-perry-smith/lambertian.jpg) | 4096×4096 RGB，8,975,275 bytes | 与 Keijiro Takahashi 的独立格式分发逐字节相同。与工作区旧 1024 色图同 UV |
| [原高度图](lee-perry-smith/bump.png) | 6000×6000 灰度 PNG，16 位，33,859,474 bytes | 与旧 4096 JPEG 的眼周区域对齐。两者缩至 1024 后，双眼区域的 Pearson r 为 0.99963 |

4K 原图确实含两侧上、下睑外围皮肤、眶下、外眦和靠鼻侧眼眶。单侧内外眦在这张图上相距约 245–260 像素。眼裂内部有人工填补，两个鼻侧内端还有极明显的平涂红斑，眉毛也已烘入色图。本次手工勾画了这些排除区。中央闭眼上睑缺少实测数据，供体没有给出粗糙度、镜面反射图或位移毫米标定。[4K 分发者与许可](https://github.com/keijiro/InfiniteScan/tree/150b6c46ebb6a011b93ed2e0fee9b612df78281b) · [源图及加工记录](sources.json)

[regions.json](lee-perry-smith/regions.json) 描述每侧的原始 UV 矩形、可用皮肤和排除区多边形、Float32 高度、有效面积和组织分区。五个皮肤分区分别为上睑外皮、下睑外皮、眶下、眼外侧、内眦旁鼻侧皮肤。十组[原分区裁片](lee-perry-smith/patches)均含带 alpha 的原色、16 位原高、配套掩膜。彩色多边形标出归类和排除范围。灰度浮雕和法线预览采用可视化增益。[双眼分区预览](lee-perry-smith/periocular-regions.png)

| UV 图像侧 | 6K 图像矩形，左上原点，右下不含 | 高度尺寸 | 可用皮肤像素 | Float32LE 字节 |
| --- | --- | --- | --- | --- |
| 左 | [2036, 1391, 2930, 2183] | 894×792 | 301,094 | 2,832,192 |
| 右 | [3061, 1391, 3956, 2183] | 895×792 | 283,310 | 2,835,360 |

每个 Float32 值等于原 16 位整数除以 65535。两块共 1,416,888 个像素还原成 uint16 后与源图零差异。有效掩膜格式是 UInt8，0 和 255 表示排除和可用。另份组织掩膜采用 0 至 6 的编号。Three.js 可通过红通道 DataTexture 按原行次序加载，使用 NoColorSpace 和 flipY=false。项目 scan-eyelid-fit.py 按这份供体的坐标转为图像坐标 (u, 1−v)，再用 sourceUV 的左右、上下界归一。如果传入的已是左上原点图像 UV，可直接用 sourceUV 归一。读取光滑梯度和生成 mip 时应只用有效邻域，防止被遮蔽的人工眼缝影响相邻像素。复现脚本 [prepare_regions.py](lee-perry-smith/prepare_regions.py) 使用项目的 .env/Scripts/python.exe。

分区另存近似 D65/sRGB 的相对 a*、b*，以同眼有效皮肤中位数为基准。例如这位供体的两侧眶下 a* 分别比各自基准低 3.09、3.00，b* 分别低 0.54、1.09。可把方向当作局部颜色层次的对照。模特色彩仍应从参考人像采样。供体亮度和绝对肤色、眉毛与人工红斑均应排除。实际扫描的中尺度褶有真实位置，应用时可把相对起伏分为已在几何中体现的宽褶和用于着色的细褶，防止同一褶重复加深。

## 可用于个人非商业项目的 Ten24 女性头部

Ten24 官方免费包的实际大小为 2,019,571,774 字节，含 90 个 ZIP 条目。已核对包里的 Face_Albedo、Face_Normal、Face_Roughness、Face_Specular 和单独 Face_Displacement.tif。实际读入的 Albedo 和 Normal 同为 8192×8192。二者在眼周确实对齐，靠睑缘和眼窝周围能看到比 LPS 更清楚的褶、细颗粒和非均匀色调，眼球与湿线另有材质。发布的脸部 UV 留有睁眼开口，眼裂中没有皮肤。从这套材质无法核验这位供体的闭眼表面。[Ten24 产品页及展示](https://www.3dscanstore.com/blog/Free-3D-Head-Model) · [官方下载](https://samplescan.s3.us-west-2.amazonaws.com/3D_ScanStore_Free+Head.zip)

产品页标注个人用途。许可条款明确允许个人非商业项目、个人解剖学习和作品集。因此，在个人电脑的 localhost 上为非商业数字人渲染实时画面有直接依据。条款另行列出公司商业研发、商业成品、扫描或衍生材质的再分发、可导出 3D 模型的角色制作器，以及用于制作线上或离线解剖／摄影浏览器的限制。应按具体用途区分。团队本轮选择 LPS 进入演示，Ten24 只核验像素和结构，本目录保留产品、授权和文件事实。下一轮私人非商业数字人渲染可单独评估这套更清楚的眼周扫描。[Ten24 授权条款](https://www.3dscanstore.com/terms-and-conditions-licensing)

## 与参考图生成色图的取舍

原参考人像的尺寸为 1536×1024，单眼裂宽约 75–82 个源像素。这个尺度能约束睑裂轮廓、眉眼间距、眼线以及局部明暗关系；原图只展示睁眼和一种照明。基于参考图生成大图，可给固定机位补充视觉上合理的肤色层次。但细褶、闭眼展开区域和高光下法线属于生成猜测。将整幅生成结果直接投影时，睫毛、眼线或高光可能跟着皮肤伸展，在反向打光时也会保留原来的亮暗。

对于会眨眼、转动并切换斜光的演示，优先保留参考人像的身份轮廓和低频色调，再把真实供体的分区高度映射到静止组织坐标。眼眶方向、睑缘、内外眦只需要配准一次，随后由上睑伸展与下睑支撑形变携带。轮廓、组织厚度、硬直的睫毛或整体闭眼曲面若仍显得人工，应评估对应几何和阴影。局部材质能改善反光与颜色层次，不能单独确定这些外形。
