import sys, platform
print("Python:", sys.version)
print("Platform:", platform.platform())
try:
    import torch
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("CUDA runtime:", torch.version.cuda)
        print("GPU:", torch.cuda.get_device_name(0))
        x = torch.randn(1024, 1024, device="cuda")
        print("GPU tensor test:", (x @ x).shape)
    else:
        print("WARNING: PyTorch cannot see CUDA. Install a CUDA-enabled PyTorch wheel and update NVIDIA driver.")
except Exception as e:
    print("PyTorch check failed:", repr(e))
for package in ["cv2", "sklearn", "skimage", "streamlit", "PIL"]:
    try:
        mod = __import__(package)
        print(package, "OK", getattr(mod, "__version__", ""))
    except Exception as e:
        print(package, "MISSING/ERROR:", e)
