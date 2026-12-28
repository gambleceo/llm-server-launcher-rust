"""Prepares one GGUF model for Strata. The launcher runs this with Strata's own Python.

Arguments: Strata's folder, the model's first file, the folder of the run configs, "mtp" when the model has a draft layer.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

root, model, configs, draft = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:] == ["mtp"]


def strata(*args, **options):
    command = [sys.executable, "-X", "utf8", "-u", *map(str, args)]
    return subprocess.run(command, cwd=root, stdin=subprocess.DEVNULL, **options)


def fail(text):
    print(f"error: {text}", flush=True)
    sys.exit(1)


def ask(*args):
    done = strata("strata.py", *args, "--output", "json", stdout=subprocess.PIPE)
    try:
        return json.loads(done.stdout)
    except ValueError:
        fail("Strata не смогла прочитать модель")


print("Смотрю, знает ли Strata эту модель…", flush=True)
build = (ask("models", "import", model, "--plan").get("plan") or {}).get("candidate_selection") or {}
if not build.get("family") or not build.get("model"):
    fail("Strata не поддерживает эту сборку модели")
# setup would download these, tens of gigabytes
for found in ask("scan", model.parent).get("builds") or []:
    missing = [m["name"] for m in found.get("missing") or [] if not m.get("optional") and m.get("role") not in ("mmproj", "mtp", "draft")]
    if missing and any(Path(f.get("path") or "") == model for f in found.get("files") or []):
        fail("Strata нужны другие файлы этой модели: " + ", ".join(missing))

before = {p: p.stat().st_mtime_ns for p in configs.glob("strata-*.json")}
done = strata("strata.py", "install", "--", "--yes", "--no-start", "--family", build["family"], "--model", build["model"],
              "--gguf-dir", model.parent, "--context", "65536", "--vision", "no", "--draft-vocab", "cyrillic")
if done.returncode:
    sys.exit(done.returncode)
written = [p for p in configs.glob("strata-*.json") if before.get(p) != p.stat().st_mtime_ns]
if not written:
    fail("Strata не записала настройки модели")

# Qwen4 has its draft layer inside the model file, but setup only downloads a separate one
config = json.loads(max(written, key=lambda p: p.stat().st_mtime_ns).read_text("utf-8-sig"))
args = config.get("args") or []
if draft and str(config.get("arch")).startswith("qwen4exp") and "--native" in args:
    folder = Path(args[args.index("--native") + 1]).with_name("mtp-rt-blk40")
    if not (folder / "draft_vocab.bin").is_file():
        print("Готовлю MTP-слой…", flush=True)
        part = folder.with_name(folder.name + ".part")
        shutil.rmtree(part, ignore_errors=True)
        made = strata("tools/qwen4_mtp_rt.py", "--gguf", model, "--out", part, "--experts", "native")
        if made.returncode or not (part / "dense.bin").is_file():
            shutil.rmtree(part, ignore_errors=True)
            print("MTP-слой не получился, модель будет работать без него.", flush=True)
        else:
            # drafts only words of its own list; the default one has no Cyrillic, and English is as fast with this one
            shutil.copy(root / "data" / "draft_vocab_cyrillic.bin", part / "draft_vocab.bin")
            shutil.rmtree(folder, ignore_errors=True)
            part.rename(folder)
print("Готово.", flush=True)
