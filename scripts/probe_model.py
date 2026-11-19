"""One CPU forward/backward characterization step, only inside a bounded Job."""
import argparse
import ctypes
from ctypes import wintypes
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from run_bounded import Extended


def bounded_job_snapshot():
    if os.name != "nt":
        raise RuntimeError("Windows Job Object enforcement required")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenJobObjectW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.OpenJobObjectW.restype = wintypes.HANDLE
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                wintypes.DWORD, ctypes.c_void_p]
    name = os.environ.get("TETRIS_VISION_JOB_NAME")
    if not name:
        raise RuntimeError("use run_bounded.py; named supervisor Job identity is required")
    job = kernel.OpenJobObjectW(0x0004, False, name)  # Query-only handle.
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        member = wintypes.BOOL()
        if not kernel.IsProcessInJob(kernel.GetCurrentProcess(), job, ctypes.byref(member)) or not member.value:
            raise RuntimeError("worker is not a member of the supervisor's named Job")
        snapshot = Extended()
        if not kernel.QueryInformationJobObject(job, 9, ctypes.byref(snapshot), ctypes.sizeof(snapshot), None):
            raise ctypes.WinError(ctypes.get_last_error())
        # One policy, one place: the ceiling is `min(physical/3, 8 GiB)` as AGENTS.md states it,
        # imported from the supervisor so a worker can never enforce a number no document names
        # (V-217: this check refused everything above `2 GiB` for the whole campaign while
        # run_bounded admitted up to `8 GiB`).
        from run_bounded import policy_ceiling_bytes

        if snapshot.basic.flags & 0x2200 != 0x2200:
            raise RuntimeError("use run_bounded.py: kernel memory and kill-on-close required")
        ceiling = policy_ceiling_bytes()
        if not 0 < snapshot.job_memory <= ceiling:
            raise RuntimeError(f"job ceiling {snapshot.job_memory} B exceeds the policy ceiling "
                               f"{ceiling} B (min(physical/3, 8 GiB)); lower --memory-mib")
        return {"memory_bytes": snapshot.job_memory, "peak_job_commit_bytes": snapshot.peak_job}
    finally:
        kernel.CloseHandle(job)


def require_bounded_job():
    return bounded_job_snapshot()["memory_bytes"]


def apply_accelerator_budget(torch_module=None):
    """Bound this process's VRAM from ``--gpu-mib`` and report what was enforced.

    A CPU Job Object bounds commit charge and says nothing about accelerator memory, so the
    accelerator needs its own declared limit (AGENTS.md). The fraction is set before any
    allocation, which is the only time ``set_per_process_memory_fraction`` is honoured.
    """
    torch = torch_module
    if torch is None:
        import torch as loaded
        torch = loaded
    reported = {"available": False, "device": None, "total_bytes": None,
                "limit_bytes": None, "declared_mib": int(os.environ.get("TETRIS_VISION_GPU_MIB", "0"))}
    if not torch.cuda.is_available():
        return reported
    total = int(torch.cuda.get_device_properties(0).total_memory)
    declared = reported["declared_mib"] * 1024**2
    limit = min(total, declared) if declared else total
    torch.cuda.set_per_process_memory_fraction(min(1.0, limit / total), 0)
    return {"available": True, "device": torch.cuda.get_device_name(0), "total_bytes": total,
            "limit_bytes": limit, "declared_mib": reported["declared_mib"]}


def select_device(requested="cpu", torch_module=None):
    """Resolve a harness's ``--device`` to a torch device and bind its VRAM budget.

    Device selection is plumbing, never a research default: ``cpu`` keeps every published
    receipt comparable, and asking for ``cuda`` goes through the same accelerator budget the
    bounded runner declares, before the first allocation. The returned block belongs in the
    run's receipt so a result can say which device produced it.
    """
    name = (requested or "cpu").strip().lower()
    if name not in {"cpu", "cuda"}:
        raise ValueError(f"device must be 'cpu' or 'cuda', not {requested!r}")
    torch = torch_module
    if torch is None:
        import torch as loaded
        torch = loaded
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda requested but this interpreter cannot see an accelerator; "
                           "use .venv-cuda (see docs/COMPUTE.md)")
    report = (apply_accelerator_budget(torch) if name == "cuda" else
              {"available": False, "device": None, "total_bytes": None, "limit_bytes": None,
               "declared_mib": int(os.environ.get("TETRIS_VISION_GPU_MIB", "0"))})
    return torch.device(name), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ceiling = require_bounded_job()  # Before importing the optional heavy runtime.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    started = time.monotonic()
    import torch
    from tetris_vision.dataset import source_digest
    from tetris_vision.losses import diagnostic_metrics, joint_loss, targets_for
    from tetris_vision.model import ModelConfig, TetrisStateNet
    from tetris_vision.preprocess import prepare_image
    from tetris_vision.render import render, sample_scene

    torch.set_num_threads(1)
    torch.manual_seed(44)
    source = source_digest()
    result = render(sample_scene(44))
    prepared = prepare_image(result.image, max_side=384)
    target = targets_for(result.state, prepared)
    model = TetrisStateNet(ModelConfig.pilot())
    outputs = model(prepared.pixels[None], prepared.valid[None])
    loss, terms = joint_loss(outputs, target)
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("nonfinite forward loss")
    loss.backward()
    if any(parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters()):
        raise RuntimeError("nonfinite gradient")
    if source_digest() != source:
        raise RuntimeError("runtime source changed during probe")
    record = {"status": "passed", "cpu_only": torch.version.cuda is None,
              "torch_version": str(torch.__version__), "threads": torch.get_num_threads(),
              "config": asdict(model.config), "parameters": sum(p.numel() for p in model.parameters()),
              "input_shape": list(prepared.pixels.shape), "loss": float(loss.detach()),
              "terms": {key: float(value.detach()) for key, value in terms.items()},
              "diagnostics": diagnostic_metrics(outputs, target), "steps": 1,
              "job_ceiling_bytes": ceiling, "runtime_source_sha256": source,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "state_sha256": hashlib.sha256(result.state.to_json().encode()).hexdigest(),
              "image_pixels_sha256": hashlib.sha256(result.image.tobytes()).hexdigest(),
              "elapsed_seconds": time.monotonic()-started,
              "claim": "Numerical/resource characterization only; no trained-model accuracy."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(record, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
