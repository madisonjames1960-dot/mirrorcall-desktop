"""Fetch a small mix of openly licensed English voices for the voice lab.

Sources (all allow this use with attribution):
- CMU ARCTIC (festvox.org): free for any use with attribution. bdl/rms = US male, slt/clb = US female,
  awb = Scottish male, ksp = Indian male.
- OpenSLR SLR70 Nigerian English (Google, CC BY-SA 4.0).
- OpenSLR SLR83 UK and Ireland English dialects (Google, CC BY-SA 4.0).

Each voice becomes one ~15 s clip (several sentences joined), 16 kHz mono, in OUT.
"""
import os, sys, tarfile, subprocess, urllib.request, random, io

OUT = sys.argv[1]
WORK = sys.argv[2]
os.makedirs(OUT, exist_ok=True); os.makedirs(WORK, exist_ok=True)
random.seed(7)

def join_to(wavs, name, seconds=15.0):
    lst = os.path.join(WORK, name + ".txt")
    with open(lst, "w") as f:
        for w in wavs:
            f.write(f"file '{w}'\n")
    out = os.path.join(OUT, name + ".wav")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", lst, "-t", str(seconds), "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", out], check=True)
    print("made", out)

def arctic(spk, names):
    url = f"http://festvox.org/cmu_arctic/packed/cmu_us_{spk}_arctic.tar.bz2"
    tb = os.path.join(WORK, f"{spk}.tar.bz2")
    if not os.path.exists(tb):
        urllib.request.urlretrieve(url, tb)
    d = os.path.join(WORK, spk)
    with tarfile.open(tb) as t:
        t.extractall(d, filter="data")
    wavs = sorted(os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs if f.endswith(".wav"))
    for i, nm in enumerate(names):
        join_to(wavs[i * 40: i * 40 + 6], nm)

def openslr(slr, zipname, names):
    from remotezip import RemoteZip
    for host in ("https://www.openslr.org", "https://us.openslr.org", "https://openslr.elda.org"):
        try:
            z = RemoteZip(f"{host}/resources/{slr}/{zipname}")
            break
        except Exception as e:
            print("openslr host failed", host, e)
    else:
        raise SystemExit("no openslr mirror")
    files = [n for n in z.namelist() if n.endswith(".wav")]
    # File names start with the speaker id: group by speaker, pick different speakers per clip.
    by = {}
    for n in files:
        spk = os.path.basename(n).split("_")[1] if "_" in os.path.basename(n) else "x"
        by.setdefault(spk, []).append(n)
    spks = sorted(by, key=lambda s: -len(by[s]))
    for i, nm in enumerate(names):
        chosen = sorted(by[spks[i]])[:6]
        local = []
        for n in chosen:
            p = os.path.join(WORK, nm + "_" + os.path.basename(n))
            with open(p, "wb") as f:
                f.write(z.read(n))
            local.append(p)
        join_to(local, nm)

jobs = [
    lambda: arctic("bdl", ["us_male_1"]),
    lambda: arctic("rms", ["us_male_2"]),
    lambda: arctic("slt", ["us_female_1"]),
    lambda: arctic("clb", ["us_female_2"]),
    lambda: arctic("awb", ["scottish_male"]),
    lambda: arctic("ksp", ["indian_male"]),
    lambda: openslr(70, "en_ng_male.zip", ["nigerian_male_1", "nigerian_male_2"]),
    lambda: openslr(70, "en_ng_female.zip", ["nigerian_female_1", "nigerian_female_2"]),
    lambda: openslr(83, "southern_english_female.zip", ["british_female_1", "british_female_2"]),
    lambda: openslr(83, "southern_english_male.zip", ["british_male"]),
]
for j in jobs:
    try:
        j()
    except Exception as e:
        print("sample fetch failed:", e)
