"""Add authenticated seeking to existing encrypted H.264/AAC chapters.

Run after changing the MP4 files, with ffmpeg and ffprobe on PATH (or set
FFMPEG and FFPROBE). No video transcoding or second copy of the movie: the
browser reorders the existing MP4 packets as instructed by a small encrypted
index. Normal letter edits and password changes can reuse these indexes.
"""
import base64
import gzip
import hashlib
import hmac
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import build_vault as vault

OUTPUT = vault.VAULT_DIR.parent / "stream"
FFMPEG = os.getenv("FFMPEG", "ffmpeg")
FFPROBE = os.getenv("FFPROBE", "ffprobe")


def b64(data):
    return base64.b64encode(data).decode("ascii")


def packets(path):
    data = subprocess.check_output([
        FFPROBE, "-v", "error", "-show_entries",
        "packet=stream_index,pos,size,pts_time,flags", "-of", "json", str(path)
    ])
    return json.loads(data)["packets"]


def fragments(movie):
    """Yield the init segment, then moof header and media bounds of each GOP."""
    pos = 0
    while pos < len(movie):
        size, kind = struct.unpack_from(">I4s", movie, pos)
        if size < 8 or pos + size > len(movie):
            raise ValueError("Unsupported MP4 box size")
        if kind == b"moof":
            header = pos
        elif kind == b"mdat":
            yield header, pos + 8, pos + size
        elif kind not in (b"ftyp", b"moov"):
            raise ValueError("Unexpected fragmented MP4 layout")
        pos += size


def stream_index(source, movie, encrypted, file):
    original = source.read_bytes()
    remux = movie.read_bytes()
    packets_list = packets(source)
    tracks = [iter([p for p in packets_list if p["stream_index"] == i]) for i in (0, 1)]
    reordered = iter(sorted(packets(movie), key=lambda p: int(p["pos"])))
    segments = []
    for header, body, limit in fragments(remux):
        if not segments:
            init = remux[:header]
        # Describe each packet by its offset in the original file. Verify
        # every byte against FFmpeg, including the last audio packet.
        spans = []
        cursor = body
        while cursor < limit:
            dest = next(reordered)
            src = next(tracks[dest["stream_index"]])
            offset, size = int(src["pos"]), int(src["size"])
            if (int(dest["pos"]) != cursor or int(dest["size"]) != size or
                    original[offset:offset+size] != remux[cursor:cursor+size]):
                raise ValueError("FFmpeg changed a packet")
            if cursor == body:
                if dest["stream_index"] != 0 or "K" not in dest["flags"]:
                    raise ValueError("Fragment must start with a video keyframe")
                time = round(float(dest["pts_time"]) * 1000)
            if spans and spans[-1][0] + spans[-1][1] == offset:
                spans[-1][1] += size
            else:
                spans.append([offset, size])
            cursor += size
        if cursor != limit:
            raise ValueError("Invalid fragment length")
        # AES-CTR can begin on any 16-byte boundary. Authenticate each
        # ciphertext interval via its digest in the HMAC-protected index.
        start = min(p for p, n in spans) // 16 * 16
        end = max(p + n for p, n in spans)
        digest = hashlib.sha256(encrypted[16+start:16+end]).digest()
        segments.append(dict(t=time, start=start, end=end, hash=b64(digest),
                             header=b64(remux[header:body]), spans=spans))
    if not segments or segments[0]["t"] != 0 or any(next(t, None) for t in [reordered, *tracks]):
        raise ValueError("Incomplete remux")
    if encrypted[8:16] != bytes(8) or len(encrypted) != len(original) + 48:
        raise ValueError("Unsupported encrypted video layout")
    return dict(file=file, size=len(encrypted), iv=b64(encrypted[:16]),
                init=b64(init), segments=segments)


def build():
    cfg = json.loads(vault.CONFIG_FILE.read_text())
    playlist = vault.PRIVATE_DIR / cfg["defaultVideo"]
    cache = json.loads(vault.VIDEO_CACHE.read_text())
    OUTPUT.mkdir(exist_ok=True)
    total = 0
    for chapter in json.loads(playlist.read_text())["chapters"]:
        source = (playlist.parent / chapter["src"]).resolve()
        if not source.is_relative_to(vault.PRIVATE_DIR.resolve()) or source.suffix.lower() != ".mp4":
            raise ValueError("Expected a local MP4")
        clip = cache[hashlib.sha256(source.read_bytes()).hexdigest()]
        name = clip["filename"]
        encrypted = (vault.VAULT_DIR / name).read_bytes()
        key = base64.b64decode(clip["key"])
        if not hmac.compare_digest(hmac.digest(key[32:], encrypted[:-32], "sha256"), encrypted[-32:]):
            raise ValueError("Video authentication failed")
        output = OUTPUT / Path(name).with_suffix(".json")
        if output.exists():
            continue
        with tempfile.NamedTemporaryFile(suffix=".mp4", dir=vault.PRIVATE_DIR) as tmp:
            subprocess.run([
                FFMPEG, "-nostdin", "-loglevel", "error", "-y", "-i", str(source),
                "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", "-movflags",
                "+frag_keyframe+default_base_moof+delay_moov+skip_trailer", tmp.name
            ], check=True)
            info = stream_index(source, Path(tmp.name), encrypted, "vault/" + name)
        data = gzip.compress(json.dumps(info, separators=(",", ":")).encode(), mtime=0)
        payload = vault.encrypt_blob(key[:32], key[32:], data)
        output.write_text(json.dumps(b64(payload)) + "\n")
        total += len(info["segments"])
        print(len(info["segments"]), "segments,", output.stat().st_size, "bytes of index", flush=True)
    print("New fragments:", total)


if __name__ == "__main__":
    build()
