# PyInstaller build recipe for MirrorCall.exe  (run build.bat on Windows)
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

datas = collect_data_files("mediapipe", includes=["**/*.tflite", "**/*.binarypb", "**/*.txt", "**/*.pbtxt"])
datas += [("mirrorcall/assets", "mirrorcall/assets"), ("README.md", "."), ("LICENSES.md", ".")]
datas += [("mirrorcall/_vendor/decart/LICENSE", "mirrorcall/_vendor/decart")]
# Full Look: LiveKit's native video library (livekit/rtc/resources/livekit_ffi.dll)
datas += collect_data_files("livekit", includes=["**/*.dll", "**/*.so", "**/*.dylib", "**/*.h", "**/*.md"])
# Record a video: FFmpeg, run as its own program (imageio_ffmpeg/binaries/ffmpeg-win-x86_64-*.exe)
datas += collect_data_files("imageio_ffmpeg", includes=["binaries/*"])
binaries = collect_dynamic_libs("mediapipe") + collect_dynamic_libs("sounddevice")
binaries += collect_dynamic_libs("livekit")

a = Analysis(
    ["launcher.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        "mediapipe.python.solutions.face_mesh",
        "mediapipe.python.solutions.selfie_segmentation",   # your own background picture
        "mediapipe.python.solutions.face_mesh_connections",
        "scipy.signal",
        "sounddevice", "_sounddevice_data",
        "pydantic", "aiofiles", "websockets", "tenacity",       # Full Look (Decart)
        "mirrorcall.updates", "mirrorcall.uitest", "mirrorcall.ui.updatebar",   # built-in updates + build test
        "mirrorcall.engines.xmax",                              # Full Look (Xmax, hidden Edge page)
        "mirrorcall.mirror_camera",                             # MirrorCall Camera (no OBS needed)
        "imageio_ffmpeg", "mirrorcall.recorder",                # Record a video
    ] + collect_submodules("livekit") + collect_submodules("mirrorcall._vendor.decart"),
    excludes=["tkinter", "jax", "jaxlib", "PySide6.QtWebEngineCore",
              "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore", "PySide6.QtQuick", "PySide6.QtQml"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="MirrorCall",
          console=False, icon=None, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="MirrorCall", upx=False)
