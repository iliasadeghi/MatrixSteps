# PyInstaller build recipe for the Windows .exe.
# Build with:  .venv\Scripts\python -m PyInstaller MatrixSteps.spec --noconfirm
# Output:      dist\MatrixSteps.exe  (one file; double-click to run)

from PyInstaller.utils.hooks import collect_submodules

a = Analysis(
    ["matrixsteps/__main__.py"],
    pathex=["."],
    datas=[("static", "static")],  # the web page; api.py finds it next to the package
    hiddenimports=collect_submodules("uvicorn") + collect_submodules("matrixsteps"),
    excludes=["tkinter", "matplotlib", "IPython", "pytest"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    name="MatrixSteps",
    console=True,  # the console window shows the address; closing it stops the app
    upx=False,
)
