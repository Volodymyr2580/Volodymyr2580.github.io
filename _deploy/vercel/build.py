"""Mirror only a successful, matching GitHub Pages build on Vercel."""
import concurrent.futures
import email.utils
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import time
import urllib.parse
import urllib.request

from checks import Links, adapt


ROOT = Path(__file__).resolve().parents[2]
ORIGIN = "https://volodymyr2580.github.io"
MARKER = "assets/pages-revision.txt"
OUTPUT = ROOT / "_public"
# Keep this subtree fixed until a separate review of the letters and media.
CHRISTMAS_TREE = "f3a0ee545043629cd5d989491ac978de94b198ab"
FOLDERS = {"assets", "blogs", "images", "notes", "playground", "research"}
VAULT = "playground/christmas/vault/"
CLIP = re.compile(r"playground/christmas/vault/v_[0-9a-f]{16}\.vbin")
# Keep the rest of the repository's ZIP archives and unrendered notes private.
CAMPUS_DOWNLOADS = {
    "playground/changshu-campus/Changshu-Campus-v1.0.zip",
    "playground/changshu-campus/readme.md",
}
EXTENSIONS = set(".css .js .html .png .jpg .jpeg .gif .webp .svg .woff .woff2 .ttf "
                 ".eot .pdf .mp4 .m4a .txt .json .lbin".split())


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=ROOT)


def inventory(sha):
    """Map public URLs to blob IDs, or None for Jekyll-rendered HTML."""
    assets = {}
    for row in git("ls-tree", "-rz", sha).decode().split("\0")[:-1]:
        meta, source = row.split("\t", 1)
        mode, kind, oid = meta.split()
        path = PurePosixPath(source)
        if source == MARKER:
            continue
        if any(p.startswith((".", "_")) or p.lower() in {"private-christmas", "diary"}
               for p in path.parts):
            continue
        if mode not in ("100644", "100755") or kind != "blob":
            continue
        if len(path.parts) > 1 and path.parts[0] not in FOLDERS:
            continue
        if source.startswith(VAULT) and not (
            source == VAULT + "index.json" or CLIP.fullmatch(source)
            or re.fullmatch(r"l_[0-9a-f]{16}\.lbin", source[len(VAULT):])
        ):
            raise ValueError("Unexpected file in the Christmas vault.")
        if CLIP.fullmatch(source) or source in CAMPUS_DOWNLOADS:
            dest = source
        elif path.suffix == ".md":
            if path.name in ("AGENTS.md", "README.md", "diary.md"):
                continue
            raw = git("cat-file", "blob", oid).decode("utf-8-sig").replace("\r\n", "\n")
            if raw.startswith("---\n"):
                fields = raw.split("\n---\n", 1)
                if len(fields) != 2:
                    raise ValueError("没有找到完整的页面配置块 " + source)
                if re.search(r"(?mi)^published:\s*false\s*$", fields[0]):
                    continue
                link = re.search(r"(?m)^permalink:[ \t]*(.+)$", fields[0])
                dest = link[1].strip().strip("\"'").lstrip("/") if link else str(path.with_suffix(".html"))
                if dest.endswith("/") or not dest:
                    dest += "index.html"
            elif source == "progress.md":
                dest = "progress.html"
            else:
                continue
            oid = None
        elif ((path.parts[0] in FOLDERS and (path.suffix.lower() in EXTENSIONS
                                            or path.name.endswith("-LICENSE")))
              or source == "wenzhe.jpg"):
            dest = source
        else:
            continue
        if (dest in assets or (oid is None and not dest.endswith(".html")) or
                any(not p or p.startswith((".", "_")) or p.lower() in {"private-christmas", "diary"}
                    for p in dest.split("/")) or any(c in dest for c in "\r\n\\?#")):
            raise ValueError("重复或不安全的输出路径 " + dest)
        assets[dest] = oid
    return assets


def route(dest):
    return "/" + (dest[:-10] if dest == "index.html" or dest.endswith("/index.html") else dest)


class NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def request(dest, sha, attempt, download=True):
    # A new commit must not pick up an earlier 10-minute CDN entry.
    query = urllib.parse.urlencode({"revision": sha, "attempt": attempt})
    url = ORIGIN + urllib.parse.quote(route(dest)) + "?" + query
    req = urllib.request.Request(url, method="GET" if download else "HEAD")
    return urllib.request.build_opener(NoRedirects).open(req, timeout=20)


def revision(sha, attempts=1):
    """Wait for Jekyll, using its build revision instead of a fixed sleep."""
    for attempt in range(attempts):
        try:
            with request(MARKER, sha, attempt) as res:
                if res.status == 200 and res.read(128).decode().strip() == sha:
                    return email.utils.parsedate_to_datetime(res.headers["Last-Modified"])
        except (OSError, ValueError) as error:
            if attempt == attempts - 1:
                raise
            print("Waiting for GitHub Pages:", error, flush=True)
        if attempt < attempts - 1:
            time.sleep(8)
    raise RuntimeError("GitHub Pages has not published this revision or it was superseded.")


def public_file(dest, oid, sha, built):
    """Require public availability. Read large static assets from the exact Git blob."""
    # Large encrypted chapters use the same verified Git blob path as PDFs.
    download = (oid is None or dest.endswith(".html") or
                (dest.startswith("playground/christmas/") and not CLIP.fullmatch(dest)))
    for attempt in range(4):
        try:
            with request(dest, sha, attempt, download) as res:
                stamp = email.utils.parsedate_to_datetime(res.headers["Last-Modified"])
                if res.status != 200 or abs((stamp - built).total_seconds()) > 60:
                    raise ValueError("Mismatched Pages build for " + dest)
                if not download:
                    data = git("cat-file", "blob", oid)
                    if int(res.headers.get("Content-Length", len(data))) != len(data):
                        raise ValueError("Mismatched public file size for " + dest)
                    return data
                data = res.read(16 * 1024 * 1024 + 1)
                if not data or len(data) > 16 * 1024 * 1024:
                    raise ValueError("Unexpected page size for " + dest)
                if oid and data != git("cat-file", "blob", oid):
                    raise ValueError("Mismatched public content for " + dest)
                if oid is None and (res.headers.get_content_type() != "text/html" or
                                    b"Wenzhe Sheng" not in data or b"</html>" not in data):
                    raise ValueError("Expected Jekyll HTML for " + dest)
                return data
        except (OSError, ValueError) as error:
            if attempt == 3:
                raise RuntimeError("Cannot verify " + dest) from error
            time.sleep(2 ** attempt)


def verify_source(sha):
    if not re.fullmatch("[0-9a-f]{40}", sha) or git("rev-parse", "HEAD").decode().strip() != sha:
        raise RuntimeError("Expected the exact Git checkout of the requested commit.")
    if git("rev-parse", sha + ":playground/christmas").decode().strip() != CHRISTMAS_TREE:
        raise RuntimeError("Christmas files changed. Confirm what can be published before syncing.")
    if git("ls-tree", "--name-only", sha, "private-christmas", "_public"):
        raise RuntimeError("The checkout contains a reserved path.")


def collect(sha, built):
    listing = inventory(sha)
    print(f"Verifying {len(listing)} public files for {sha[:12]}", flush=True)
    files = {}
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        tasks = {pool.submit(public_file, name, oid, sha, built): name
                 for name, oid in listing.items()}
        for task in concurrent.futures.as_completed(tasks):
            files[tasks[task]] = task.result()
            if len(files) % 100 == 0:
                print(f"Verified {len(files)} files", flush=True)
    adapt(files)
    Links(files).audit()
    return files


def main():
    if os.environ.get("VERCEL_GIT_COMMIT_REF") != "main":
        raise RuntimeError("Only the main branch may be mirrored.")
    sha = os.environ["VERCEL_GIT_COMMIT_SHA"]
    verify_source(sha)
    print("Waiting for the matching GitHub Pages build", sha[:12], flush=True)
    built = revision(sha, attempts=36)
    files = collect(sha, built)
    if revision(sha) != built:
        raise RuntimeError("GitHub Pages changed while building. Aborting.")
    files[MARKER] = (sha + "\n").encode()
    OUTPUT.mkdir()
    for name, data in files.items():
        path = OUTPUT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as target:
            target.write(data)
    print(f"Published directory ready: {len(files)} files, {sum(n.endswith('.html') for n in files)} pages")


if __name__ == "__main__":
    main()
