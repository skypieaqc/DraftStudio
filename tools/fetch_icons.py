"""Şampiyon portre simgelerini Riot Data Dragon'dan indirip `data/icons.bin`
içine paketler (yalnız geliştirme zamanı; uygulama simgeleri ikili dosyaya gömer).

Kullanım:
    python tools/fetch_icons.py [--version 16.24.1]

Dosya biçimi (src/icons.rs `parse_bin` ile aynı):
    "LOLI" | sürüm u32 | kayıt sayısı u32 | { şampiyon dizini u32 | uzunluk u32 | PNG baytları }...
"""
import argparse
import json
import struct
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def latest_version() -> str:
    with urllib.request.urlopen("https://ddragon.leagueoflegends.com/api/versions.json", timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=None, help="Data Dragon sürümü (varsayılan: en son)")
    args = ap.parse_args()
    version = args.version or latest_version()

    meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    champs = meta["champions"]
    out = bytearray()
    out += b"LOLI"
    out += struct.pack("<II", 1, len(champs))
    missing = []
    for ch in champs:
        key = ch["key"]
        url = f"https://ddragon.leagueoflegends.com/cdn/{version}/img/champion/{key}.png"
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                png = r.read()
        except Exception as e:  # noqa: BLE001
            missing.append(f"{key}: {e}")
            continue
        out += struct.pack("<II", ch["index"], len(png))
        out += png
    if missing:
        print("Eksik simgeler:", file=sys.stderr)
        for m in missing:
            print("  ", m, file=sys.stderr)
    target = DATA / "icons.bin"
    target.write_bytes(bytes(out))
    print(f"{version}: {len(champs) - len(missing)}/{len(champs)} simge -> {target} ({len(out)} bayt)")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
