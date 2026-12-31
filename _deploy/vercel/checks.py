"""Keep navigation on the mirror and verify its local dependencies."""
import hashlib
from html.parser import HTMLParser
import io
import re
import tarfile
import urllib.parse
import urllib.request


KATEX = "research/rl-seismic-inversion/mentor-experiment-report/phase5_final/katex/"
FONT_SOURCE = "https://registry.npmjs.org/katex/-/katex-0.16.22.tgz"
FONT_PACKAGE_SHA256 = "e9e0d167db3175481cbadaff38e8d90b130f6a3ddb451a47e43c577fd511f365"


def complete_fonts(files):
    """Add only missing fonts for the precise KaTeX version already in the report."""
    css = files.get(KATEX + "katex.min.css", b"").decode()
    missing = set(re.findall(r"url\((fonts/KaTeX_[\w-]+\.(?:ttf|woff2?))\)", css))
    missing = {name for name in missing if KATEX + name not in files}
    if not missing:
        return
    with urllib.request.urlopen(FONT_SOURCE, timeout=40) as response:
        body = response.read(8 * 1024 * 1024)
    if hashlib.sha256(body).hexdigest() != FONT_PACKAGE_SHA256:
        raise ValueError("KaTeX 发布包校验失败")
    with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as package:
        for name in ("katex.min.css", "katex.min.js"):
            if package.extractfile("package/dist/" + name).read() != files[KATEX + name]:
                raise ValueError("研究报告更换了 KaTeX 版本，请重新核对字体。")
        for name in missing:
            files[KATEX + name] = package.extractfile("package/dist/" + name).read()
        files[KATEX + "LICENSE.txt"] = package.extractfile("package/LICENSE").read()


def campus_downloads(files):
    """Keep the international release intact and serve the same archive locally."""
    folder = "playground/changshu-campus/"
    if folder + "index.html" not in files:
        return
    archive = "Changshu-Campus-v1.0.zip"
    if hashlib.sha256(files[folder + archive]).hexdigest() != (
            "12544b2d38a425d3da90e7cb639433aa48398c09d5bb25b8e609e08dc787feda"):
        raise ValueError("Campus ZIP does not match the published v1.0 checksum.")
    repo = "https://github.com/Volodymyr2580/Volodymyr2580.github.io/"
    local = "https://volodymyr.cn/" + folder
    for page in ("index.html", "guide/index.html", "readme.md"):
        content = files[folder + page].decode("utf-8")
        content = content.replace("https://volodymyr2580.github.io/" + folder, local)
        content = content.replace(repo + "releases/download/changshu-campus-v1.0/" + archive,
                                  local + archive)
        content = content.replace(repo + "blob/main/" + folder + "readme.md", local + "guide/")
        content = content.replace('href="' + repo + 'releases/tag/changshu-campus-v1.0"',
                                  'download="readme.md" href="readme.md"')
        content = content.replace(">发布页</span>", ">下载说明</span>").replace(
            ">Release</span> ↗", ">Save README</span> ↓")
        content = content.replace("若在 GitHub 发布页下载，选择这个同名附件，跳过自动生成的 Source code。", "")
        content = content.replace("https://github.com/zhu-xlab/GlobalBuildingAtlas",
                                  "https://source.coop/tge-labs/globalbuildingatlas-lod1")
        if repo in content:
            raise ValueError("Campus link still depends on GitHub in " + page)
        files[folder + page] = content.encode("utf-8")


def adapt(files):
    campus_downloads(files)
    # Limit fixes to rendered HTML. Keep canonical URLs and GitHub metadata intact.
    for name in list(files):
        if not name.endswith(".html") or name.startswith("playground/christmas/"):
            continue
        html = files[name].decode()
        html = re.sub(r'(?i)(<a\b[^>]*?\bhref=["\x27])https://volodymyr2580\.github\.io/',
                      lambda m: m[1] + "/", html)
        for picture in ("game.jpg", "juwu.jpg", "cf5ddd12bbd79767b19b8a5f4fb68cee.jpg"):
            if "blogs/" + picture in files:
                html = html.replace('src="/blogs/.assets/' + picture + '"',
                                    'src="/blogs/' + picture + '"')
        if name == "notes/fwi/old-vault/old-vault-001/index.html":
            html = html.replace('src="assets/old-vault-001/', 'src="/notes/FWI/old-vault/assets/old-vault-001/')
        files[name] = html.encode()
    complete_fonts(files)


class Links(HTMLParser):
    def __init__(self, site):
        super().__init__()
        self.site = site
        self.checked = 0

    def check(self, link):
        if not link or link.startswith("#"):
            return
        url = urllib.parse.urlsplit(urllib.parse.urljoin("https://volodymyr.cn/" + self.name, link))
        if url.hostname != "volodymyr.cn":
            return
        path = urllib.parse.unquote(url.path).lstrip("/")
        if not path or path.endswith("/"):
            path += "index.html"
        if path not in self.site and path + "/index.html" not in self.site:
            raise ValueError(f"站内链接失效 {self.name} → {path}")
        self.checked += 1

    def handle_starttag(self, tag, attrs):
        for kind, value in attrs:
            if kind in {"src", "href", "poster", "data-src"}:
                self.check(value)

    def audit(self):
        for name, content in self.site.items():
            self.name = name
            if name.endswith(".html"):
                self.reset()
                self.feed(content.decode())
                self.close()
            if name.endswith(".css"):
                for link in re.findall(r"url\(([^)]+)\)", content.decode()):
                    self.check(link.strip("\"' "))
        print(f"通过 {self.checked} 处站内引用检查")
