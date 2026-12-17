#!/usr/bin/env python3
"""
Super 8 Cross-Layer Emulsion Rescue — Portable CLI Wrapper

Purely mathematical (zero generative AI) restoration for severely fogged and
reticulated aged color-reversal motion picture film scans (e.g., Agfa Moviechrome 40,
Ektachrome, Kodachrome) where one emulsion layer survives beneath shared chemical fog.

Requirements:
  - Python 3.9+ (standard library only; Pillow optional for comparison header labels)
  - ffmpeg & ffprobe in PATH
  - g++ (or clang++) with OpenMP support
  - libfftw3f shared library (single-precision FFTW3)

Examples:
  # Full restoration with organic 8mm film grain (recommended Variant C):
  python3 restore.py --input scan_color.mov --output-dir ./out --profile sharp_grain

  # Fast 5-second test clip around 01:10:
  python3 restore.py --input scan_color.mov --output-dir ./test_out \\
      --profile sharp_grain --clip-start 69.5 --clip-duration 5.0

  # Include a 3-panel synchronized comparison video against an existing B&W deliverable:
  python3 restore.py --input scan_color.mov --output-dir ./out --compare-bw scan_bw.mov
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
SRC_CPP = REPO_DIR / "src" / "restore_engine.cpp"


def probe_video(video_path: Path) -> tuple[int, int, float, float]:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,duration:format=duration",
        "-of", "json", str(video_path),
    ]
    out = subprocess.check_output(cmd, text=True)
    data = json.loads(out)
    stream = data["streams"][0]
    width = int(stream["width"])
    height = int(stream["height"])
    rate_str = stream.get("r_frame_rate", "25/1")
    if "/" in rate_str:
        num, den = rate_str.split("/")
        fps = float(num) / max(1.0, float(den))
    else:
        fps = float(rate_str)
    dur_str = stream.get("duration") or data.get("format", {}).get("duration") or "60.0"
    duration = float(dur_str)
    return width, height, fps, duration


def is_dir_executable(test_dir: Path) -> bool:
    """Check whether binaries compiled into test_dir can be executed (detects noexec mounts)."""
    try:
        test_dir.mkdir(parents=True, exist_ok=True)
        probe_sh = test_dir / ".exec_probe.sh"
        probe_sh.write_text("#!/bin/sh\nexit 0\n")
        probe_sh.chmod(0o755)
        res = subprocess.run([str(probe_sh)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        probe_sh.unlink(missing_ok=True)
        return res.returncode == 0
    except Exception:
        return False


def ensure_engine_binary(build_dir_arg: str | None) -> Path:
    candidates = []
    if build_dir_arg:
        candidates.append(Path(build_dir_arg).expanduser().resolve())
    else:
        candidates.append(REPO_DIR / "build")
        candidates.append(Path.home() / ".cache" / "super8-crosslayer-rescue" / "build")

    chosen_dir = None
    for cand in candidates:
        if is_dir_executable(cand):
            chosen_dir = cand
            break
    if chosen_dir is None:
        raise RuntimeError(
            "Could not find an executable build directory (filesystem may be mounted noexec). "
            "Pass --build-dir pointing to an executable directory."
        )

    bin_path = chosen_dir / "restore_engine"
    needs_build = (not bin_path.exists()) or (SRC_CPP.stat().st_mtime > bin_path.stat().st_mtime)
    if needs_build:
        cxx = os.environ.get("CXX", "g++")
        cmd = [cxx, "-std=c++17", "-O3", "-march=native", "-fopenmp", "-Wall", "-Wextra", str(SRC_CPP)]
        if platform.system() == "Linux":
            cmd += ["-ldl", "-lm"]
        else:
            cmd += ["-lm"]
        cmd += ["-o", str(bin_path)]
        print("[Build]", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    return bin_path


def run_cmd(cmd: list[str]):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def build_comparison_video(bw_mov: Path, color_mov: Path, sync_mp4: Path, out_mp4: Path, fps: float):
    filter_complex = (
        "[0:v]scale=640:480:flags=area,setsar=1[bw];"
        "[1:v]scale=640:480:flags=area,setsar=1[col];"
        "[2:v]scale=640:480:flags=lanczos,setsar=1[res];"
        "[bw][col][res]hstack=inputs=3,format=yuv420p[out]"
    )
    run_cmd([
        "ffmpeg", "-hide_banner", "-loglevel", "warning", "-y",
        "-i", str(bw_mov),
        "-i", str(color_mov),
        "-i", str(sync_mp4),
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-r", f"{fps:.6f}", "-movflags", "+faststart",
        str(out_mp4),
    ])


def main():
    parser = argparse.ArgumentParser(
        description="Purely mathematical (zero-AI) cross-layer restoration for aged Super 8 / cine color-reversal scans."
    )
    parser.add_argument("--input", "-i", required=True, help="Path to unclipped 10-bit/12-bit color film scan (.mov/.mp4/.mkv)")
    parser.add_argument("--output-dir", "-o", required=True, help="Directory for restored videos and CSV signal catalog")
    parser.add_argument(
        "--profile", "-p",
        default="sharp_grain",
        choices=["sharp_grain", "balanced_grain", "smooth", "raw_3f_grain"],
        help="Restoration texture profile (default: sharp_grain — preserves crisp facial detail & organic 8mm grain)",
    )
    parser.add_argument("--build-dir", default=None, help="Executable directory for compiled C++ engine binary")
    parser.add_argument("--calib-file", default=None, help="Optional path to reuse an existing calibration .bin file")
    parser.add_argument("--clip-start", type=float, default=None, help="Start time (seconds) for fast test clip mode")
    parser.add_argument("--clip-duration", type=float, default=None, help="Duration (seconds) for fast test clip mode")
    parser.add_argument("--compare-bw", default=None, help="Optional path to original B&W scan for 3-panel comparison MP4")
    args = parser.parse_args()

    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"ERROR: '{tool}' not found in PATH. Please install FFmpeg.")

    color_mov = Path(args.input).expanduser().resolve()
    if not color_mov.exists():
        sys.exit(f"ERROR: input file not found: {color_mov}")

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    width, height, fps, duration = probe_video(color_mov)
    print(f"[Probe] {color_mov.name}: {width}x{height} @ {fps:.4f} fps, duration={duration:.2f}s", flush=True)

    engine = ensure_engine_binary(args.build_dir)
    geom_flags = [
        "--width", str(width),
        "--height", str(height),
        "--fps", f"{fps:.6f}",
        "--duration", f"{duration:.3f}",
    ]

    calib_path = Path(args.calib_file).expanduser().resolve() if args.calib_file else (out_dir / "cross_spectral_calib.bin")
    if not calib_path.exists():
        run_cmd([str(engine), *geom_flags, "calibrate", str(color_mov), str(calib_path)])

    if args.clip_start is not None and args.clip_duration is not None:
        prefix = f"clip_{args.profile}_{int(args.clip_start)}s"
        run_cmd([
            str(engine), *geom_flags, "clip",
            str(color_mov), str(calib_path), str(out_dir),
            args.profile, f"{args.clip_start:.3f}", f"{args.clip_duration:.3f}", prefix,
        ])
        return

    run_cmd([str(engine), *geom_flags, "full", str(color_mov), str(calib_path), str(out_dir), args.profile])

    if args.compare_bw:
        bw_mov = Path(args.compare_bw).expanduser().resolve()
        sync_mp4 = out_dir / f"restored_sync_fps_{args.profile}.mp4"
        comp_mp4 = out_dir / f"comparison_3panel_{args.profile}.mp4"
        if bw_mov.exists() and sync_mp4.exists():
            build_comparison_video(bw_mov, color_mov, sync_mp4, comp_mp4, fps)


if __name__ == "__main__":
    main()
