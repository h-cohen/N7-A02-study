"""Write experiments/env/env.json and ENV.md. Run with CUDA_VISIBLE_DEVICES=<idle idx>."""
import json, platform, subprocess, os, shutil, sys, hashlib
import torch, transformers, timm, open_clip, wilds, numpy, scipy, sklearn, pandas, pyarrow, yaml, matplotlib, safetensors, huggingface_hub, torchvision
sh = lambda c: subprocess.check_output(c, shell=True, text=True).strip()
x = torch.randn(1024,1024,device="cuda"); ok = bool(torch.isfinite(x@x).all())
gpus = sh("nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader").splitlines()
du = lambda p: dict(zip(("total_gb","used_gb","free_gb"), [round(v/1e9) for v in shutil.disk_usage(p)]))
gpu_util_mem = sh("nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader").splitlines()
e = dict(
 gpus=gpus, n_gpus=len(gpus), driver=gpus[0].split(", ")[-1], gpu_util_mem_snapshot=gpu_util_mem,
 sanity_gpu_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
 torch=torch.__version__, torch_cuda_runtime=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
 cuda_sanity_matmul_ok=ok, sanity_gpu=torch.cuda.get_device_name(0),
 python=platform.python_version(), transformers=transformers.__version__, timm=timm.__version__,
 open_clip=open_clip.__version__, wilds=wilds.__version__, numpy=numpy.__version__, scipy=scipy.__version__,
 sklearn=sklearn.__version__, pandas=pandas.__version__, pyarrow=pyarrow.__version__, torchvision=torchvision.__version__,
 safetensors=safetensors.__version__, huggingface_hub=huggingface_hub.__version__, matplotlib=matplotlib.__version__,
 uv=sh("uv --version"), os=sh("grep PRETTY_NAME /etc/os-release | cut -d= -f2").strip('"'), kernel=platform.release(),
 cpu=sh("lscpu | grep 'Model name' | cut -d: -f2").strip(), cpu_threads=os.cpu_count(),
 ram_gb=round(os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')/1e9), disk_root=du("/"), disk_data=du("/data"),
 git_head=sh("git rev-parse HEAD"), git_dirty=bool(sh("git status --porcelain -- pyproject.toml uv.lock scripts")),
 env_paths=dict(venv=os.environ.get("UV_PROJECT_ENVIRONMENT"), HF_HOME=os.environ.get("HF_HOME"), UV_CACHE_DIR=os.environ.get("UV_CACHE_DIR"), data="/data/hadar/radnopt-ssl/data", sys_executable=sys.executable),
 uv_lock_sha256=hashlib.sha256(open("uv.lock","rb").read()).hexdigest(),
 nvidia_smi_gpu_model_all_same=len({g.split(", ")[1] for g in gpus})==1)
json.dump(e, open("experiments/env/env.json","w"), indent=1)
print(json.dumps(e, indent=1))
