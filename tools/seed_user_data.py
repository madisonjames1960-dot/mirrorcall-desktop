"""Build machine only: makes customer data (a twin, a saved Xmax key, settings) to prove updates keep it.
Usage: python tools/seed_user_data.py hashes.json   (writes the SHA-256 of every file in the data folder)"""
import hashlib, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mirrorcall import tracking
from mirrorcall.config import Settings
from mirrorcall.engines import full_look
from mirrorcall.paths import data_dir
from mirrorcall.profiles import ConsentRecord, ProfileManager
from mirrorcall.samples import sample_face

img = sample_face()
pm = ProfileManager()
pid = pm.create("Kept Twin", img, tracking.detect_once(img), ConsentRecord("Kept Twin", "I agree", time.time(), True, "seed"))
s = Settings.load()
s.active_profile = pid
s.save()
full_look.save_key("xmax-saved-key-0123456789")
(data_dir() / "licence.json").write_text(json.dumps({"key": "MCK1.seed.licence", "seen": time.time()}), encoding="utf-8")


def hashes():
    root = data_dir()
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(hashes(), indent=1), encoding="utf-8")
    print(f"data folder {data_dir()}: {len(hashes())} files")
