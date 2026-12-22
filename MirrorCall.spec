# PyInstaller build recipe for MirrorCall.exe  (run build.bat on Windows)
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

datas = collect_data_files("mediapipe", includes=["**/*.tflite", "**/*.binarypb", "**/*.txt", "**/*.pbtxt"])
datas += [("mirrorcall/assets", "mirrorcall/assets"), ("README.md", "."), ("LICENSES.md", ".")]
datas += [("mirrorcall/_vendor/decart/LICENSE", "mirrorcall/_vendor/decart")]
# Full Look: LiveKit's native video library (livekit/rtc/resources/livekit_ffi.dll)
datas += collect_data_files("livekit", includes=["**/*.dll", "**/*.so", "**/*.dylib", "**/*.h", "**/*.md"])
binaries = collect_dynamic_libs("mediapipe") + collect_dynamic_libs("sounddevice") + collect_dynamic_libs("onnxruntime")
binaries += collect_dynamic_libs("livekit") + collect_dynamic_libs("av") + collect_dynamic_libs("pylibsrtp")
binaries += collect_dynamic_libs("google_crc32c")

a = Analysis(
    ["launcher.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        "mediapipe.python.solutions.face_mesh",
        "mediapipe.python.solutions.pose",
        "mediapipe.python.solutions.selfie_segmentation",   # your own background picture
        "mediapipe.python.solutions.face_mesh_connections",
        "scipy.signal",
        "sounddevice", "_sounddevice_data",
        "onnxruntime",                                        # Face Swap on the laptop
        "pydantic", "aiofiles", "websockets", "tenacity",       # Full Look (Decart)
        "fal_client", "msgpack", "httpx", "httpx_sse", "asyncstdlib",          # Full Look via fal.ai
    ] + collect_submodules("livekit") + collect_submodules("mirrorcall._vendor.decart")
      + collect_submodules("aiortc") + collect_submodules("aioice") + collect_submodules("av")
      + collect_submodules("pylibsrtp") + collect_submodules("pyee")
      + collect_submodules("anam") + collect_submodules("mirrorcall.avatars") + ["dotenv"],   # AI avatar engines
    excludes=["tkinter", "jax", "jaxlib", "PySide6.QtWebEngineCore",
              "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore", "PySide6.QtQuick", "PySide6.QtQml"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="MirrorCall",
          console=False, icon=None, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="MirrorCall", upx=False)
