# PyInstaller build recipe for MirrorCall.exe  (run build.bat on Windows)
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

datas = collect_data_files("mediapipe", includes=["**/*.tflite", "**/*.binarypb", "**/*.txt", "**/*.pbtxt"])
datas += [("mirrorcall/assets", "mirrorcall/assets"), ("README.md", "."), ("LICENSES.md", ".")]
binaries = collect_dynamic_libs("mediapipe") + collect_dynamic_libs("sounddevice") + collect_dynamic_libs("onnxruntime")

a = Analysis(
    ["launcher.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        "mediapipe.python.solutions.face_mesh",
        "mediapipe.python.solutions.pose",
        "mediapipe.python.solutions.face_mesh_connections",
        "scipy.spatial._qhull", "scipy.signal",
        "sounddevice", "_sounddevice_data",
        "onnxruntime", "onnx", "onnx.numpy_helper",          # free Face Swap test on the laptop
    ],
    excludes=["tkinter", "jax", "jaxlib", "PySide6.QtWebEngineCore",
              "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore", "PySide6.QtQuick", "PySide6.QtQml"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="MirrorCall",
          console=False, icon=None, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="MirrorCall", upx=False)
