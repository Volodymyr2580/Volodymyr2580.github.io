# volodymyr.cn 的同步方式

日常只需按原来的方式把想公开的修改推送到 GitHub 的 `main` 分支。GitHub Pages 仍从仓库根目录生成学术主页。Vercel 通过 Git 集成收到同一次推送，运行 `vercel.json` 中的命令，等 GitHub Pages 生成的 `/assets/pages-revision.txt` 显示相同的提交编号，再同步网页。两个域名的这个文件可以用来对照版本。

- Vercel 只发布新建的 `_public`。脚本从提交记录选取允许的路径，并向 GitHub Pages 核实文件已公开。网页由 GitHub Pages 渲染，大文件从对应的 Git 版本读取。
- `checks.py` 把站内跳转保留在当前域名，修正已知的图片路径，补齐研究报告的 KaTeX 字体并检查站内引用。原文章不受影响。
- 不要把私密材料加入公开仓库。同步会跳过 `_site`、日记、隐藏目录及开发文件。圣诞项目锁定在经确认的版本。更换前应先检查要公开的文件和访问权限，得到授权后再更新 `CHRISTMAS_TREE`。镜像检查无法阻止 GitHub Pages 自身发布已推送的内容。
- 如果构建失败，现有线上版本保持不变。先检查 GitHub Pages 的构建状态和两个版本号，再查看 Vercel 的构建日志。上游已发布且仅网络超时的情况下，可在 Vercel 对最新的 `main` 选择 Redeploy。新增资源目录或文件类型时，检查 `build.py` 的允许列表。

## 圣诞信件

邀请页在 `/playground/christmas/invite/`。公开信也需要取信密钥。加密的分段访谈仅允许使用 `playground/christmas/vault/v_十六位随机十六进制.vbin` 形式的文件名，按同一版本的 Git 文件读取。该目录的其他内容只能是密钥索引 `index.json` 和加密信件 `.lbin`。不要把名单、密钥、二维码卡片、原信或原片提交给 Git。

下一次更新时，先在本地检查信件和播放，再确认暂存区仅包含准备公开的文件。用 `git write-tree --prefix=playground/christmas/` 读取暂存区中该目录的版本号。同一次提交须将审核后的版本号写入 `build.py` 里的 `CHRISTMAS_TREE`，否则同步会暂停。
