# 江苏省常熟中学 · 校园三维漫游

[回到项目页](https://volodymyr2580.github.io/playground/changshu-campus/) · [下载浏览版 ZIP](https://github.com/Volodymyr2580/Volodymyr2580.github.io/releases/download/changshu-campus-v1.0/Changshu-Campus-v1.0.zip) · Volodymyr / v1.0

这是个人制作的校园空间重建。打开后先看教学楼围合的院子，想进教室就跳到第 **710** 帧，想认路就跳到第 **1640** 帧。只需 Blender，解压后可离线看，无需安装插件、开启脚本或下载贴图。

## 第一次打开

1. 在电脑上安装免费的 [Blender](https://www.blender.org/download/)，推荐 [4.5 LTS](https://www.blender.org/releases/4-5/)。本包使用 Windows 版 4.5.17 LTS 制作和验证。
2. 下载 `Changshu-Campus-v1.0.zip`，将它完整解压到本地。若在 GitHub 发布页下载，选择这个同名附件，跳过自动生成的 Source code。
3. 启动 Blender，用 **文件 → 打开**（File → Open）选择解压后的 `Changshu-Campus-View.blend`。保留“加载界面 / Load UI”，自动运行 Python 可保持关闭。首次载入请等模型显示完成。
4. 看到红砖教学楼就打开成功了。底部时间轴右侧有当前帧数字 **1075**。单击数字，输入下表中的帧号，按 Enter 即可换景。若镜头没有跟随，把指针移入三维视图，按小键盘 **0** 切回相机。

## 挑一处看看

| 输入帧号 | 可以看到 |
| ---: | --- |
| 450 | 一号楼、旗杆与“大海”浮雕 |
| 710 | 高三（16）班的讲台与四联绿板 |
| 810 | 玻璃圆塔与地球仪雕塑 |
| 930 | 院士墙与二校门一带 |
| 1075 | 教学楼和内院，初始视角 |
| 1155 | 蓝色跑道、看台与球场 |
| 1640 | 楼群、河道与操场的相对位置 |

在相机视图里，按 **Shift + ←** 回到起点（第 253 帧），按 **空格** 播放或暂停。全程无声，至第 1690 帧结束。机器较慢时可以直接输入帧号看静态画面。

## 自己转一转

把鼠标移到三维视图里。以下快捷键按 Blender 默认键位编写。

- **小键盘 0** 退出或返回相机。没有小键盘时，用三维视图的 **视图 → 摄像机 → 活动摄像机**（View → Cameras → Active Camera），或单击右侧相机图标。
- 按住鼠标中键拖动可旋转，按 **Shift + 中键** 拖动可平移，滚轮可缩放。选中一栋楼后，用 **视图 → 框显所选**（Frame Selected，小键盘句点）把它移到视野中央。
- 迷路时按 **Home** 框显全部，或切回相机并输入 **1075**。希望保留自己的视角或修改时，请用“另存为”保存一份副本。

## 排查问题

- **画面全灰或颜色不对**　按 **Z** 选 **实体 / Solid**，在实体着色下拉菜单中把颜色设为 **材质 / Material**。浏览版使用材质色，没有照片贴图。
- **看不到时间轴**　切回顶部 **Layout / 布局** 工作区。如果打开时没有加载界面，重新打开文件并勾选 Load UI。
- **转动时卡顿**　先停止播放，缩小窗口，在实体着色下拉菜单里关闭 Cavity（空腔）和 Shadows（阴影）。模型约有 351 万个网格顶点，低配置电脑可先看项目页的预览图。
- **解压失败或提示文件受损**　重新下载 ZIP。包内模型应为 77,337,999 字节。Windows 可在解压目录的 PowerShell 运行 `Get-FileHash .\Changshu-Campus-View.blend -Algorithm SHA256`。

模型文件 SHA-256

```text
30d28c2a0103a134b7d43489e8bd5496a8d22f6ffa645433fc39e5e18efe66c8
```

## 范围与署名

本项目为个人回忆与学习作品，未经学校官方出品或测绘验收。楼体、植物、室内布置和部分道路经过估算、简化和艺术处理。模型仅供浏览与空间关系讨论，不能用作测绘、导航或工程依据。

本版从整校动画工程提取，保留可编辑几何、材质色和 12 个相机段。移除了原始影像、照片贴图、配乐、城市远景及部分高密度植被、动物和影片效果。教室和墙面上的部分图文已简化。仅供个人非商业浏览与学习。发布者未授予第三方素材、校名或标识的商业使用权。

校园建筑根据照片和公开参考重建。前期地理资料经过配准、筛选、估高、简化和手工修订，原数据各自保留原有许可。以下列出参考来源，下载包不随附底图或原始数据库。

- 道路及部分轮廓 © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)，经 [OpenFreeMap](https://openfreemap.org/) 和 [OpenMapTiles](https://openmaptiles.org/) 等来源。涉及的数据库衍生部分保留 [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)。
- 区域建筑外形与高度参考 Zhang、Zhao 与 Long 的 [CMAB v7](https://doi.org/10.6084/m9.figshare.27992417.v7)、Shi 等的 [East Asian Building Dataset](https://doi.org/10.5281/zenodo.8174931)、Wu 等的 [CNBH-10m](https://doi.org/10.5281/zenodo.7923866)，均为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。前期远景参考 Zhu 等的 [GlobalBuildingAtlas](https://github.com/zhu-xlab/GlobalBuildingAtlas)，补充数据为 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。
- 植被与地表参考 Meta 与 WRI 的 [CHMv2](https://registry.opendata.aws/dataforgood-fb-forestsv2/)，以及经修改的 2025、2026 年 [Copernicus Sentinel 数据](https://registry.opendata.aws/sentinel-2-l2a-cogs/)。原工程植物及材质参考 [Poly Haven](https://polyhaven.com/license)（CC0）。地球仪海岸线简化自 [Natural Earth](https://www.naturalearthdata.com/)。
