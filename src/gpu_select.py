import json
import os
import subprocess
from typing import Any

_MAX_MEMORY_RATIO = 0.90
_MIN_FREE_MIB = 4096.0
_MAX_IDLE_UTILIZATION = 10.0


def _gpu_score(entry: dict[str, Any]) -> tuple[float, float, int]:
    memory_used = float(entry.get("memory.used", 0.0))
    memory_total = float(entry.get("memory.total", 1.0))
    free_mib = memory_total - memory_used
    utilization = float(entry.get("utilization.gpu", 100.0))
    index = int(entry["index"])
    return (utilization, -free_mib, index)


def _detect_gpus_with_gpustat() -> list[dict[str, Any]]:
    result = subprocess.run(
        ["gpustat", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    return [
        {
            "index": gpu["index"],
            "utilization.gpu": gpu.get("utilization.gpu", 100),
            "memory.used": gpu.get("memory.used", 0),
            "memory.total": gpu.get("memory.total", 1),
        }
        for gpu in payload.get("gpus", [])
    ]


def _detect_gpus_with_nvidia_smi() -> list[dict[str, Any]]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    gpus = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        index, utilization, memory_used, memory_total = [
            item.strip() for item in line.split(",")
        ]
        gpus.append(
            {
                "index": int(index),
                "utilization.gpu": float(utilization),
                "memory.used": float(memory_used),
                "memory.total": float(memory_total),
            }
        )
    return gpus


def auto_select_visible_gpu() -> int | None:
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return None
    try:
        gpus = _detect_gpus_with_gpustat()
    except Exception:
        try:
            gpus = _detect_gpus_with_nvidia_smi()
        except Exception:
            return None
    if not gpus:
        return None
    eligible = []
    for gpu in gpus:
        memory_used = float(gpu.get("memory.used", 0.0))
        memory_total = float(gpu.get("memory.total", 1.0))
        free_mib = memory_total - memory_used
        memory_ratio = memory_used / memory_total if memory_total > 0 else 1.0
        if (
            memory_ratio <= _MAX_MEMORY_RATIO
            and free_mib >= _MIN_FREE_MIB
        ):
            eligible.append(gpu)
    if not eligible:
        return None
    idle = [
        gpu
        for gpu in eligible
        if float(gpu.get("utilization.gpu", 100.0)) <= _MAX_IDLE_UTILIZATION
    ]
    pool = idle if idle else eligible
    best = min(pool, key=_gpu_score)
    selected = int(best["index"])
    os.environ["CUDA_VISIBLE_DEVICES"] = str(selected)
    return selected
