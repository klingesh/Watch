import importlib.util
import json
import sys
from pathlib import Path

source = Path(__file__).resolve().parent / "repos/OpenCut-AI/services/face-service/app.py"
spec = importlib.util.spec_from_file_location("opencut_face", source)
service = importlib.util.module_from_spec(spec)
spec.loader.exec_module(service)
frames = service._detect_faces_in_video(sys.argv[1], sample_interval=0.5)
print(json.dumps(frames))

