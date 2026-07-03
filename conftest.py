import os, pathlib

_DATA = pathlib.Path(__file__).resolve().parent / "data"
os.environ.setdefault("IOTJ_HFSS_SCHED_LIBRARY_PATH", str(_DATA / "torso_scheduler_library.csv"))
