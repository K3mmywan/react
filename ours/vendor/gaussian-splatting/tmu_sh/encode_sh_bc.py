#!/usr/bin/env python3
"""Encode SH coefficient images to BC1/2/3/4/5/7 DDS with min/max normalization.

BC4 is single-channel, so each RGB SH coefficient is represented by three DDS
files.  BC5 is two-channel, so it uses an RG DDS plus a B DDS.  The companion
decoded_sh_images.npy is an evaluation-side reconstruction and is excluded
from deployment-size accounting.
"""
from __future__ import annotations

import argparse, json, os, shutil, subprocess, tempfile
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOOL = REPO_ROOT / "gaussian-splatting" / "tmu_sh" / "nvtt_bc6h_tool"
TOOLS_DIR = REPO_ROOT / "tools"

def run(cmd, env): subprocess.run([str(x) for x in cmd], check=True, env=env)
def env():
    e = dict(os.environ); e["LD_LIBRARY_PATH"] = str(TOOLS_DIR) + (":" + e["LD_LIBRARY_PATH"] if e.get("LD_LIBRARY_PATH") else "")
    return e

def encode_one(tool, e, image, fmt, quality, device, path, tmp):
    raw, decoded = tmp / (path.stem + ".raw"), tmp / (path.stem + ".decoded.raw")
    raw.write_bytes(np.ascontiguousarray(image.astype(np.float32)).tobytes())
    run([tool, "encode", raw, image.shape[1], image.shape[0], "f32", fmt, quality, device, path], e)
    run([tool, "decode", path, "unsigned", decoded], e)
    return np.fromfile(decoded, dtype=np.float32).reshape(image.shape)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, type=Path); p.add_argument("--out", required=True, type=Path)
    p.add_argument("--format", choices=("bc1", "bc2", "bc3", "bc4", "bc5", "bc7"), required=True)
    p.add_argument("--tool", type=Path, default=DEFAULT_TOOL); p.add_argument("--quality", default="normal", choices=("fastest","normal","production","highest")); p.add_argument("--device", default="cuda", choices=("cuda","cpu"))
    p.add_argument("--start-coeff", type=int, default=1); p.add_argument("--coeff-count", type=int, default=15)
    a = p.parse_args(); images = np.load(a.input).astype(np.float32, copy=False)
    if images.ndim != 4 or images.shape[-1] != 3 or images.shape[1] % 4 or images.shape[2] % 4: raise ValueError("expected [coeff,H,W,3], H/W multiples of 4")
    if a.start_coeff < 0 or a.start_coeff + a.coeff_count > images.shape[0]: raise ValueError("invalid coefficient range")
    a.out.mkdir(parents=True, exist_ok=True); e = env(); selected = images[a.start_coeff:a.start_coeff+a.coeff_count]
    mins = selected.reshape(a.coeff_count, -1, 3).min(1); maxs = selected.reshape(a.coeff_count, -1, 3).max(1); scales = np.maximum(maxs-mins, 1e-12)
    reconstructed = np.empty_like(selected); files=[]; tmp=Path(tempfile.mkdtemp(prefix="sh_bc_"))
    try:
      for local, coeff in enumerate(range(a.start_coeff, a.start_coeff+a.coeff_count)):
        norm=np.clip((images[coeff]-mins[local])/scales[local],0,1)
        if a.format in ("bc1","bc2","bc3","bc7"):
          path=a.out/f"coeff_{coeff:02d}.dds"; dec=encode_one(a.tool,e,norm,a.format,a.quality,a.device,path,tmp); files.append(path)
        elif a.format == "bc4":
          channels=[]
          for c in range(3):
            packed=np.zeros_like(norm); packed[...,0]=norm[...,c]
            path=a.out/f"coeff_{coeff:02d}_c{c}.dds"; d=encode_one(a.tool,e,packed,"bc4",a.quality,a.device,path,tmp); channels.append(d[...,0]); files.append(path)
          dec=np.stack(channels,axis=-1)
        else:
          rg=np.zeros_like(norm); rg[...,:2]=norm[...,:2]
          p0=a.out/f"coeff_{coeff:02d}_rg.dds"; d0=encode_one(a.tool,e,rg,"bc5",a.quality,a.device,p0,tmp)
          b=np.zeros_like(norm); b[...,0]=norm[...,2]
          p1=a.out/f"coeff_{coeff:02d}_b.dds"; d1=encode_one(a.tool,e,b,"bc5",a.quality,a.device,p1,tmp)
          dec=np.stack((d0[...,0],d0[...,1],d1[...,0]),axis=-1); files += [p0,p1]
        reconstructed[local]=dec*scales[local]+mins[local]
    finally: shutil.rmtree(tmp, ignore_errors=True)
    np.save(a.out/"decoded_sh_images.npy", reconstructed)
    norm={"mode":"per_coeff_channel","range":"minmax","start_coeff":a.start_coeff,"coeff_count":a.coeff_count,"mins":mins.tolist(),"scales":scales.tolist(),"format":a.format,"layout":"rgb" if a.format in ("bc1","bc2","bc3","bc7") else ("three_bc4" if a.format=="bc4" else "rg_plus_b_bc5")}
    (a.out/"normalization.json").write_text(json.dumps(norm,indent=2)+"\n")
    total=sum(f.stat().st_size for f in files)
    (a.out/"metrics.json").write_text(json.dumps({"format":a.format,"dds_total_bytes":total,"original_bytes":int(selected.nbytes),"decoded_sh_images":"decoded_sh_images.npy"},indent=2)+"\n")
    print(json.dumps({"format":a.format,"dds_files":len(files),"dds_bytes":total},indent=2))
if __name__ == "__main__": main()
