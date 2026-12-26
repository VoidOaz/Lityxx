import glob
import os
import shutil
import subprocess

# 1) Kurulu sürümü anında göster
rev_file = os.path.expanduser("~/.lityx/.fast_rev")
rev = open(rev_file, encoding="utf-8").read().strip() if os.path.exists(rev_file) else "bilinmiyor"
print(f"KURULU SURUM: {rev}", flush=True)

# 2) Input'tan working'e kopyala (Fine-Tuning için egitim.lx + model.lai + veri_seti_2.json)
os.makedirs("/kaggle/working", exist_ok=True)
for fname in ("egitim.lx", "model.lai", "veri_seti_2.json"):
    matches = glob.glob(f"/kaggle/input/**/{fname}", recursive=True)
    if not matches:
        raise FileNotFoundError(f"/kaggle/input altında {fname} bulunamadı!")
    dst = f"/kaggle/working/{fname}"
    shutil.copy2(matches[0], dst)
    print(f"KOPYALANDI: {matches[0]} -> {dst} ({os.path.getsize(dst):,} bayt)", flush=True)

# 3) Canlı (tamponsuz) çalıştır + OpenBLAS spin-wait kapat
env = os.environ.copy()
env["OPENBLAS_NUM_THREADS"] = "1"
env["OMP_NUM_THREADS"] = "1"

with open("/kaggle/working/egitim.log", "w", encoding="utf-8") as logf:
    proc = subprocess.Popen(
        ["stdbuf", "-oL", "-eL", "lx", "run", "egitim.lx"],
        cwd="/kaggle/working",
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
        logf.write(line)
        logf.flush()
    rc = proc.wait()

print(f"\n[BITTI] exit_code={rc}", flush=True)
