import os, pathlib

# Keep Triton's compiled launchers next to the project. On the Windows dev box, Application Control blocks fresh DLLs
# under the user profile more often than under the project drive.
os.environ.setdefault("TRITON_CACHE_DIR", str(pathlib.Path(__file__).resolve().parent.parent / "build" / "triton"))
