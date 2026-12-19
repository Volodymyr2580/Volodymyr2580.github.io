#!/usr/bin/env python3
"""
Encrypt private Christmas Markdown letters (private-christmas/letters/*.md)
and videos (private-christmas/videos/*) into playground/christmas/vault/
using zero-dependency Python stdlib + macOS /usr/bin/openssl (AES-256-CTR + HMAC-SHA256).

All letters require a code, including the shared Christmas letter. The video
and captions are available to every recipient, but the texts are independent.

Usage:
  python3 _playground/christmas/build_vault.py
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRIVATE_DIR = ROOT / "private-christmas"
LETTERS_DIR = PRIVATE_DIR / "letters"
CONFIG_FILE = PRIVATE_DIR / "config.json"
KEYS_FILE = PRIVATE_DIR / "keys.json"
VIDEO_CACHE = PRIVATE_DIR / ".clip-cache.json"
VAULT_DIR = ROOT / "playground" / "christmas" / "vault"

PBKDF2_ITERATIONS = 600_000
LETTER_PAD_BLOCK = 4096
MAX_RECOMMENDED_VIDEO_MB = 25


def normalize_name(value: str) -> str:
    text = unicodedata.normalize("NFKC", value or "").strip().lower()
    return "".join(text.split())


def normalize_code(value: str) -> str:
    text = unicodedata.normalize("NFKC", value or "").strip().upper()
    return "".join(text.split()).replace("-", "")


def aes_ctr_xor(enc_key: bytes, iv: bytes, data: bytes) -> bytes:
    proc = subprocess.run(
        [
            "openssl",
            "enc",
            "-aes-256-ctr",
            "-K",
            enc_key.hex(),
            "-iv",
            iv.hex(),
        ],
        input=data,
        capture_output=True,
        check=True,
    )
    return proc.stdout


def encrypt_blob(enc_key: bytes, mac_key: bytes, plaintext: bytes) -> bytes:
    """Return IV (16B: 8B random nonce + 8B zero counter) || Ciphertext || HMAC-SHA256 (32B)."""
    iv = secrets.token_bytes(8) + b"\x00" * 8
    ciphertext = aes_ctr_xor(enc_key, iv, plaintext)
    mac = hmac.new(mac_key, iv + ciphertext, hashlib.sha256).digest()
    return iv + ciphertext + mac


def derive_slot_keys(norm_code: str, salt: bytes) -> tuple[str, bytes, bytes]:
    secret_input = norm_code.encode("utf-8")
    dk = hashlib.pbkdf2_hmac("sha256", secret_input, salt, PBKDF2_ITERATIONS, dklen=96)
    tag = hashlib.sha256(dk[:32]).hexdigest()[:32]
    return tag, dk[32:64], dk[64:96]


def parse_names(raw_names: str) -> list[str]:
    text = raw_names.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    parts = re.split(r"[,，、]+", text)
    cleaned: list[str] = []
    for part in parts:
        item = part.strip().strip('"').strip("'")
        if item:
            cleaned.append(item)
    return cleaned


def parse_markdown_letter(path: Path) -> dict[str, object]:
    content = path.read_text(encoding="utf-8").lstrip("\ufeff")
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", content, re.DOTALL)
    if not match:
        raise ValueError(f"{path.name}: missing frontmatter block (--- ... ---).")

    fm_text, body = match.group(1), match.group(2)
    meta: dict[str, str] = {}
    for line in fm_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            continue
        key, val = stripped.split(":", 1)
        meta[key.strip()] = val.strip().strip('"').strip("'")

    # Strip HTML comments so template helper notes never enter the letter
    clean_body = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL)
    paragraphs = [line.strip() for line in clean_body.splitlines() if line.strip()]

    enabled_str = meta.get("enabled", "false").lower()
    enabled = enabled_str in {"true", "yes", "1", "on"}
    public_str = meta.get("public", "false").lower()
    is_public = public_str in {"true", "yes", "1", "on"}

    return {
        "id": path.stem,
        "enabled": enabled,
        "public": is_public,
        "names": parse_names(meta.get("names", "")),
        "code": meta.get("code", ""),
        "envelopeRecipient": meta.get("envelope_recipient", ""),
        "greeting": meta.get("greeting", ""),
        "paragraphs": paragraphs,
        "signaturePrefix": meta.get("signature_prefix", ""),
        "signatureName": meta.get("signature_name", ""),
        "date": meta.get("date", ""),
        "footnote": meta.get("footnote", ""),
        "video": meta.get("video", "default"),
        "videoCaption": meta.get("video_caption", ""),
    }


def save_private(path: Path, data: dict) -> None:
    # A partially-written key file must never replace the previous one.
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    Path(f.name).replace(path)


def reply_settings():
    """Optional, private delivery settings. Never reuse an invitation or admin key here."""
    path = PRIVATE_DIR / ".reply-settings.json"
    if not path.exists():
        return {}, set()
    data = json.loads(path.read_text(encoding="utf-8"))
    ticket = data["replyTicket"]
    if not re.fullmatch(r"[A-Za-z0-9_-]{43}", ticket):
        raise ValueError("Invalid private reply ticket")
    return {"replyTicket": ticket}, set(data.get("localCopies", []))


def letter_files():
    _, local = reply_settings()
    return sorted(p for p in LETTERS_DIR.glob("*.md") if p.name not in local)


def issue_keys(use_existing: bool = False) -> None:
    """Issue once per enabled letter. Rebuilding must never invalidate an invitation."""
    issued = json.loads(KEYS_FILE.read_text(encoding="utf-8")) if KEYS_FILE.exists() else {}
    for path in letter_files():
        item = parse_markdown_letter(path)
        if not item["enabled"] or item["id"] in issued:
            continue
        previous = str(item["code"])
        if use_existing and not item["public"] and previous and not previous.startswith("TODO"):
            code = previous
        else:
            alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
            code = "-".join("".join(secrets.choice(alphabet) for _ in range(4)) for _ in range(4))
        issued[item["id"]] = code
    save_private(KEYS_FILE, issued)


def package_video(path: Path, vault: Path, cache: dict, clips: dict) -> dict:
    """Resolve a single video or a playlist relative to its private manifest."""
    if path in cache:
        return cache[path]
    if not path.is_relative_to(PRIVATE_DIR.resolve()) or not path.is_file():
        raise ValueError(f"Expected a file in {PRIVATE_DIR}: {path}")

    if path.suffix.lower() == ".json":
        items = json.loads(path.read_text(encoding="utf-8"))["chapters"]
        if not items:
            raise ValueError(f"Empty video playlist: {path}")
        chapters = []
        for item in items:
            clip = (path.parent / item["src"]).resolve()
            if clip.suffix.lower() not in {".mp4", ".webm"}:
                raise ValueError(f"Invalid playlist clip: {clip}")
            info = {k: item[k] for k in ("id", "title", "zh", "en", "duration", "cues")}
            chapters.append({**info, **package_video(clip, vault, cache, clips)})
        entry = {"chapters": chapters}
    else:
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > MAX_RECOMMENDED_VIDEO_MB:
            print(f"Large clip: {path.name} ({size_mb:.1f} MB).")
        # Reuse only a byte-for-byte verified ciphertext from the last build.
        # Changing a letter should not add another full movie to Git history.
        plain = path.read_bytes()
        digest = hashlib.sha256(plain).hexdigest()
        old = clips.get(digest, {})
        filename = old.get("filename", "")
        if (re.fullmatch(r"v_[0-9a-f]{16}\.vbin", filename)
                and (VAULT_DIR / filename).is_file()
                and hashlib.sha256((VAULT_DIR / filename).read_bytes()).hexdigest() == old["sha256"]):
            encrypted = (VAULT_DIR / filename).read_bytes()
            key = old["key"]
        else:
            enc, mac = secrets.token_bytes(32), secrets.token_bytes(32)
            filename = f"v_{secrets.token_hex(8)}.vbin"
            encrypted = encrypt_blob(enc, mac, plain)
            key = base64.b64encode(enc + mac).decode("ascii")
            clips[digest] = {"filename": filename, "key": key, "sha256": hashlib.sha256(encrypted).hexdigest()}
        (vault / filename).write_bytes(encrypted)
        entry = {
            "vaultFile": f"vault/{filename}",
            "mimeType": "video/webm" if path.suffix.lower() == ".webm" else "video/mp4",
            "keyB64": key,
        }
    cache[path] = entry
    return entry


def build(vault: Path) -> int:
    if not LETTERS_DIR.is_dir():
        print(f"Error: {LETTERS_DIR} not found.", file=sys.stderr)
        return 1

    config: dict[str, str] = {}
    if CONFIG_FILE.is_file():
        config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    default_video_src = str(config.get("defaultVideo", "")).strip()
    default_video_caption = str(config.get("defaultVideoCaption", "")).strip()

    reply, _ = reply_settings()
    md_files = letter_files()
    if not md_files:
        print(f"Warning: no .md files found in {LETTERS_DIR}.")

    if not KEYS_FILE.exists():
        raise ValueError("Run build_vault.py --issue-keys first. Keep a private backup of keys.json.")
    issued = json.loads(KEYS_FILE.read_text(encoding="utf-8"))
    clips = json.loads(VIDEO_CACHE.read_text()) if VIDEO_CACHE.is_file() else {}
    salt = secrets.token_bytes(16)
    slots: list[dict[str, str]] = []
    pending_slots = []
    seen_tags: set[str] = set()
    encrypted_videos: dict[Path, dict] = {}
    published_count = 0
    public_published = False
    skipped: list[str] = []

    for md_path in md_files:
        item = parse_markdown_letter(md_path)
        item_id = str(item["id"])
        is_public = bool(item["public"])

        if not item["enabled"]:
            skipped.append(f"{item_id} (enabled=false)")
            continue

        norm_code = normalize_code(issued.get(item_id, ""))
        minimum_length = 9 if is_public else 10
        if len(norm_code) < minimum_length or norm_code.isdigit() or norm_code.startswith("TODO"):
            raise ValueError("Missing or weak letter key. Check keys.json or run with --issue-keys.")
        if is_public and public_published:
            raise ValueError("Only one shared letter may be enabled.")

        names = [n for n in item["names"] if normalize_name(n)]  # type: ignore[arg-type]
        if not is_public and not names:
            raise ValueError("Missing recipient on an enabled letter.")

        paragraphs = item["paragraphs"]
        if not paragraphs:
            raise ValueError("Empty enabled letter.")

        video_field = str(item["video"]).strip()
        video_caption = str(item["videoCaption"]).strip()
        is_default_video = video_field.lower() in {"", "default"}
        is_no_video = video_field.lower() in {"none", "null", "false", "no"}

        video_entry = None
        if not is_no_video:
            resolved_src = default_video_src if is_default_video else video_field
            final_caption = video_caption or (default_video_caption if is_default_video else "")
            if not resolved_src:
                raise ValueError("Missing configured video. Set video: none for text only.")
            video_path = (PRIVATE_DIR / resolved_src).resolve()
            video_entry = {
                **package_video(video_path, vault, encrypted_videos, clips),
                "caption": final_caption,
            }

        fallback_name = names[0] if names else "Friend"
        letter_payload: dict[str, object] = {
            "envelopeRecipient": item["envelopeRecipient"] or f"To: {fallback_name}",
            "greeting": item["greeting"] or f"Dear {fallback_name},",
            "paragraphs": paragraphs,
            "signaturePrefix": item["signaturePrefix"],
            "signatureName": item["signatureName"] or "文哲",
            "date": item["date"] or "2026 年圣诞",
            "footnote": str(item.get("footnote", "")).strip(),
            "video": video_entry,
        }

        public_published |= is_public
        l_enc = secrets.token_bytes(32)
        l_mac = secrets.token_bytes(32)
        letter_bytes = json.dumps(letter_payload, ensure_ascii=False).encode("utf-8")
        # Pad JSON with trailing spaces to a 4KB boundary to obscure exact letter length
        pad_len = (LETTER_PAD_BLOCK - (len(letter_bytes) % LETTER_PAD_BLOCK)) % LETTER_PAD_BLOCK
        if pad_len:
            letter_bytes += b" " * pad_len
        encrypted_letter = encrypt_blob(l_enc, l_mac, letter_bytes)
        l_filename = f"l_{secrets.token_hex(8)}.lbin"
        (vault / l_filename).write_bytes(encrypted_letter)

        # The password dialog can prefetch just the sealed messages. Keep
        # the original packet for media metadata and older invitation pages.
        slot_payload = json.dumps(
            {
                "letterFile": f"vault/{l_filename}",
                "letterKeyB64": base64.b64encode(l_enc + l_mac).decode("ascii"),
                "message": {k: v for k, v in letter_payload.items() if k != "video"},
                "hasVideo": video_entry is not None,
                **reply,
            },
            ensure_ascii=False,
        ).encode("utf-8")

        tag, slot_enc_key, slot_mac_key = derive_slot_keys(norm_code, salt)
        if tag in seen_tags:
            print(
                f"Error: duplicate secret code detected in [{item_id}]. Each letter must have a unique code.",
                file=sys.stderr,
            )
            return 1
        seen_tags.add(tag)
        pending_slots.append((tag, slot_enc_key, slot_mac_key, slot_payload))
        published_count += int(not is_public)

    # Keep all messages the same size so the index does not disclose lengths.
    largest = max((len(s[3]) for s in pending_slots), default=0)
    padded_size = largest + (-largest % 1024)
    for tag, slot_enc_key, slot_mac_key, slot_payload in pending_slots:
        encrypted_slot = encrypt_blob(slot_enc_key, slot_mac_key, slot_payload.ljust(padded_size))
        slots.append(
            {
                "tag": tag,
                "payload": base64.b64encode(encrypted_slot).decode("ascii"),
            }
        )

    if not slots:
        raise ValueError("No enabled letters.")
    secrets.SystemRandom().shuffle(slots)

    index_data = {
        "version": 1,
        "kdf": "PBKDF2-SHA256",
        "iterations": PBKDF2_ITERATIONS,
        "saltB64": base64.b64encode(salt).decode("ascii"),
        "slots": slots,
    }
    (vault / "index.json").write_text(
        json.dumps(index_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"Vault built at {vault}: {published_count} private letter(s) published "
        f"({len(slots)} code slot(s), {sum('vaultFile' in v for v in encrypted_videos.values())} unique video(s)), "
        f"public letter={'yes' if public_published else 'no'}."
    )
    print(f"Skipped {len(skipped)} disabled draft(s).")
    save_private(VIDEO_CACHE, clips)
    return 0


def main() -> int:
    if not PRIVATE_DIR.is_dir():
        print(f"Error: {PRIVATE_DIR} not found.", file=sys.stderr)
        return 1
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--issue-keys", action="store_true", help="Create keys only for new, enabled letters.")
    parser.add_argument("--keep-existing", action="store_true", help="Import existing codes when issuing keys.")
    args = parser.parse_args()
    if args.issue_keys:
        issue_keys(args.keep_existing)
    # A missing clip or invalid letter must not destroy the previous vault.
    staging = Path(tempfile.mkdtemp(prefix=".vault-", dir=PRIVATE_DIR))
    result = build(staging)
    if result:
        return result
    backup = staging.with_name(staging.name + "-previous")
    if VAULT_DIR.exists():
        VAULT_DIR.rename(backup)
    try:
        staging.rename(VAULT_DIR)
    except OSError:
        if backup.exists():
            backup.rename(VAULT_DIR)
        raise
    print(f"Ready at {VAULT_DIR}")
    if backup.exists():
        print(f"Previous vault saved at {backup}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
