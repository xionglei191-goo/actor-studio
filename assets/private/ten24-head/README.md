# Ten24 女性扫描头部 · 本机私人研发

这里存放 Ten24 / 3D Scan Store 官方 Free HD Female Head 资产的 26 个原始文件。用途为本机的个人非商业数字人研发和渲染。当前版本从 2,019,571,774 字节 ZIP 的指定字节区间读取了 311,018,058 字节的压缩成员数据，相当于原包的 15.4%。解包后原件合计 367,005,392 字节，保留原目录名、原始字节、ZIP CRC32 和逐文件 SHA-256。[下载与原规格](https://www.3dscanstore.com/blog/Free-3D-Head-Model) · [许可原文](https://www.3dscanstore.com/terms-and-conditions-licensing) · [原件清单](source-manifest.json)

## 可以从哪里开始

| 用途 | 本地原件 |
| --- | --- |
| 作者布置的 Blender 场景和材质接线 | [Blender Scene.blend](Blender/Blender%20Scene.blend) |
| 中性、可编辑四边头模，保持原 DiffuseUV | [FBX/Head.fbx](FBX/Head.fbx) 或 [OBJ/Head.obj](OBJ/Head.obj) |
| 左右眼球、镜片、湿线、眉毛和睫毛 | [FBX 目录](FBX/) |
| 真实 8192×8192 脸部 Albedo、Normal、Roughness、Specular | [Face 目录](Textures/JPG/Face/) |
| 真实 8192×8192 原始单通道 16 位无损高度 | [Face_Displacement.tif](Textures/Displacement/Face_Displacement.tif) |
| 眼球材质、镜片法线、湿线和微法线 | [Eyes](Textures/JPG/Eyes/) · [Masks](Textures/JPG/Masks/) |

Blender 5.2.3 LTS 在后台禁用自动执行并直接读取了场景数据，全程没有渲染。头 FBX 含 12,466 个顶点、12,410 个四边面、1 套 DiffuseUV；三角化为 24,820 个三角形。头 FBX 没有形态键、顶点组、皮肤变形器或动画曲线。FBX 元数据中存在默认动画层和栈，二者为空。整份 Blender 场景同样没有任何 Shape Key、Armature 或 Action。压缩包文件目录无独立闭眼或表情扫描；未下载的 7 级 ZBrush ZTL 未做内部审计。当前可直接编辑的是中性睁眼头模，闭眼中部需要另外建模、绑定或采集。[原生 FBX 与完整 Blender 对象、材质逐结点审计](source-geometry.json) · [全包 90 个条目](archive-index.json)

Blender 原场景对象包括 Head、Eye Wet、Lens Left、Lens Right、Realtime Eyeball Left、Realtime Eyeball Right、Brows、Lashes、Teeth 和 Tongue。头及上述部件均挂 2 级视口／渲染细分。这个子集覆盖面部与眼部，嘴内材质和 HDRI 另留在官方 ZIP 中。基于官方场景处理皮肤时，可指向私有目录下同名 JPEG。

## 坐标与材质

作者场景采用 Blender Z 轴向上，面部朝 −Y。原场景设为公制、scale_length 为 1，界面显示厘米。场景头对象含 100 倍缩放，世界包围盒从 [−11.83717, −14.80278, 5.68951] 到 [11.68512, 7.16710, 39.67656]。独立 Head.fbx 经本地 Blender 的原生导入器后，头对象缩放为 0.01，世界头高只有 0.00339870 个单位。两条导入路径的默认结果相差 10,000 倍，组装时应在同一空间统一定标。场景左右眼球包围盒中心距约 5.934 个场景单位，可作登记点；材料未给出该模特实测瞳距。

头材质为 Material.001。Face_Albedo 以 sRGB 读取，再经肤色混合送入 Base Color。Face_Roughness 与 Face_Specular 以 Non-Color 读取，分别经曲线接入 Roughness 和 Specular IOR Level。Face_Normal 与 Face_Micro Normal 以 Non-Color 读取，通过 Overlay 后直接进入 Blender 切线空间 Normal Map，Strength 为 1，图中没有翻转绿色通道的操作。原始场景头材质没有接入独立的 Face_Displacement.tif；另外使用高度时需要处理它和已有法线对相同结构的重复响应。Eye_Wet.jpg 经亮度／对比调节进入湿线的镜面强度。镜片和湿线在原场景中的 Alpha 均为 0.1。

## 来源与复核

每个原件来自同一版本 S3 对象。下载时用 If-Match 锁定官方 multipart ETag，服务器须返回与请求一致的 206 区间。逐成员核对原始长度和 ZIP CRC32，落盘后重新读取以校验 SHA-256。分段下载没有得到整包 SHA-256，因此记录了 HTTP ETag、ZIP 中央目录 SHA-256 和所有已取得原件的 SHA-256。资源核验以 [SHA256SUMS.txt](SHA256SUMS.txt)、[图像头与复核结果](verified-files.json) 和 [来源记录](source-manifest.json) 为准。

已保存授权页的完整官方 HTTP 内容、与浏览器脚本分离的纯文本、产品页和二者 SHA-256。[授权全文](legal/official-license.txt) · [原文及获取记录](legal/license-sources.json) · [个人使用产品页](https://www.3dscanstore.com/blog/Free-3D-Head-Model)

个人非商业数字人渲染依本产品的个人许可进行。官方另行区分商业成品、企业商业研发、对外分发原件或衍生材质、可导出 3D 模型的角色制作器，以及在线／离线解剖或摄影浏览器。此私有原件不属于公共网页资产或开放许可的 LPS 素材。上述文件未修改，工程重定向和演示导出可以使用独立输出目录保存。[官方适用条款](https://www.3dscanstore.com/terms-and-conditions-licensing)
