---
layout: null
permalink: /playground/changshu-campus/guide/
title: 常熟中学校园三维漫游使用说明
---
<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{ page.title }} · Volodymyr</title>
<style>
*{box-sizing:border-box}
body{margin:0 auto;max-width:820px;padding:0 5vw;background:#faf9f5;color:#202e2a;font:16px/1.8 system-ui,"PingFang SC","Microsoft YaHei",sans-serif;overflow-wrap:anywhere}
@media(min-width:920px){body{padding:0 24px}}
header,footer{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;padding:20px 0;gap:10px;font-size:14px}
header{border-bottom:1px solid #cdd4c9}
footer{border-top:1px solid #cdd4c9;margin-top:36px}
a{color:#155747;text-underline-offset:4px}
a:hover{color:#9a432c}
header a{text-decoration:none}
header a:last-child{background:#174e41;color:white;padding:7px 14px;border-radius:6px}
h1,h2{font-family:Georgia,"Songti SC","SimSun",serif;line-height:1.35}
h1{font-size:clamp(27px,4.7vw,39px);margin:36px 0 12px}
h2{margin:36px 0 12px;font-size:24px}
table{width:100%;border-collapse:collapse}
td,th{padding:6px 14px;text-align:left;border-bottom:1px solid #d8dad0}
th{background:#e3eee7}
td:first-child,th:first-child{white-space:nowrap}
code{color:#8d422c;white-space:pre-wrap;overflow-wrap:anywhere}
ol,ul{padding-left:1.4em}li+li{margin-top:10px}
</style>
</head>
<body>
<header><a href="../">← 返回校园预览</a><a href="../Changshu-Campus-v1.0.zip" download>↓ 下载模型 · 75.5 MB</a></header>
<main>
{% capture campus_readme %}{% include_relative readme.md %}{% endcapture %}
{{ campus_readme | markdownify }}
</main>
<footer><span>Wenzhe Sheng · Volodymyr</span><a href="../readme.md" download="readme.md">↓ 保存说明文件 readme.md</a></footer>
</body>
</html>
