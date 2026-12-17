# Super 8 Cross-Layer Emulsion Rescue

**Purely mathematical (zero generative AI) latent image recovery from severely fogged and reticulated aged color-reversal motion picture film scans.**

Built in C++17 (OpenMP + FFTW3) with a zero-dependency Python 3 wrapper. Originally created to rescue a **36-year-old undeveloped Agfa Moviechrome 40 Super 8** cartridge filmed at my parents' wedding in **July 1988** (expiry February 1991, developed and scanned in 2024 by **Film Rescue Europe**, Order #3125).

> **Zero Generative Image AI / Zero Hallucination:** Every face, ribbon, fold of fabric, and car silhouette shown below comes strictly from deterministic classical signal processing on real photons captured on film in July 1988—no neural networks, diffusion models, or synthetic upscalers touch the pixels. *(While the image restoration pipeline itself is 100% classical mathematics, the physical diagnosis, mathematical formulation, and C++17/Python codebase were researched and engineered using **Google Antigravity** with **Orchestrator**, **Gemini 4 Carbon**, and **Gemini 4 Neon**.)*

---

## Visual Results (Frame-Exact Before & After)

Each three-panel plate compares the exact same physical Super 8 frame:  
**Left:** Returned B&W deliverable · **Center:** Returned 10-bit ProRes 422 HQ Color scan · **Right:** Mathematical recovery (`sharp_grain` profile).

![Decorated Wedding Car (00:05)](assets/comparison_01_wedding_car_00m05s.jpg)
*00:05 — Ribbon-decorated 1980s wedding car, floral hood ornament, headlights, windshield, and standing guest (`r = 0.964`).*

![Newlyweds & Guests by Stone Wall (01:10)](assets/comparison_02_newlyweds_wall_01m10s.jpg)
*01:10 — Recognizable facial features of the bride (white dress & veil/hat), groom (dark suit & lapel boutonniere), and wedding guests in front of a stone wall (`r = 0.957`).*

![Wedding Party Walking Past Parked Car (01:16)](assets/comparison_03_street_walk_01m16s.jpg)
*01:16 — Bride, groom, guests, belted dress with wristwatch, Czechoslovak road sign, and parked car (`r = 0.957`).*

![Wedding Procession Finale (03:10)](assets/comparison_04_procession_finale_03m10s.jpg)
*03:10 — Smiling bride with bouquet and smiling groom leading the entire wedding procession toward the camera (`r = 0.932`).*

---

## Why the Footage Looked Lost — and How Physics Brought It Back

### 1. Differential Emulsion Layer Survival (36 Years Unprocessed)
Measuring spatial correlation between consecutive unique physical Super 8 frames (where chemical grain on frame $t$ and frame $t+1$ is statistically independent, so any positive correlation proves genuine scene light) exposed extreme layer asymmetry in the aged **Agfa Moviechrome 40** reversal stock:

| Emulsion Layer | Dye Formed | Consecutive-Frame Correlation | Physical State After 36 Years |
| :--- | :--- | :---: | :--- |
| **Top (Blue-sensitive)** | Yellow dye | `r ≈ 0.01–0.03` | Destroyed by base fog & reticulation |
| **Middle (Green-sensitive)** | Magenta dye | `r ≈ 0.01–0.03` | Destroyed by base fog & reticulation |
| **Bottom (Red-sensitive)** | **Cyan dye** | **`r ≈ 0.60–0.97`** | **Strong surviving positive latent image** |

### 2. Why Standard B&W Conversion Destroys SNR by ~20× (−13 dB)
Comparing the two returned ProRes files revealed that the Black & White deliverable was not a separate silver scan (`r = 0.956` grain-for-grain with the Color file; `r = 0.94` with Green alone, with ~10% shadow clipping). Standard Rec. 709 luminance desaturation computes:

$$
Y_{\mathrm{Rec.709}} = 0.2126\,R + \mathbf{0.7152\,G} + 0.0722\,B
$$

Because **79% of the luminance weight** comes from the dead Green and Blue layers, standard B&W conversion discards 79% of the surviving Red-layer signal and floods it with pure reticulation noise.

### 3. Using Dead Emulsion Layers as a Physical Noise Reference (−93.21% Noise Variance)
Because reticulation blisters, emulsion micro-cracks, and pinholes physically span all three emulsion layers together, frame-difference noise in `R` correlates tightly at the single-pixel level with the signal-free noise in `G` and `B`:

$$
\mathrm{corr}(\mathrm{Noise}_{R},\ \mathrm{Noise}_{G}) = \mathbf{0.932}, \qquad \mathrm{corr}(\mathrm{Noise}_{R},\ \mathrm{Noise}_{B}) = \mathbf{0.916}
$$

The dead `G` and `B` channels therefore act as a **near-exact physical measurement of the reticulation sitting on top of `R`**. Subtracting them in 2D Fourier space—which naturally accounts for ProRes 4:2:2 (`yuv422p10le`) horizontal 2:1 chroma subsampling and inter-layer optical MTF—gives:

$$
\hat{S}_0(k_x, k_y) = \hat{R}(k_x, k_y) - W_G(k_x, k_y)\,\hat{G}(k_x, k_y) - W_B(k_x, k_y)\,\hat{B}(k_x, k_y)
$$

Calibrated automatically on 25 consecutive unique frame differences over a $32 \times 32$ wavevector grid, this single algebraic step removes **93.21% of single-frame noise variance** *before* any spatial or temporal filtering (compared to `87.47%` for scalar $R - w_G G - w_B B$).

---

## Complete 7-Stage Mathematical Pipeline

1. **Global 2D-FFT Cross-Spectral Calibration (`calibrate`)**: Automatically samples frame pairs across the reel, rejects scene cuts, and solves per-wavevector noise-cancellation transfer functions $W_G(k_x, k_y)$ and $W_B(k_x, k_y)$.
2. **Exact Inverse-Telecine Deduplication (e.g., `25 fps → 18.00 fps`)**: Detects bit-exact / near-exact duplicate frames (`MAE < 25` in 16-bit RGB). On Order #3125, **1,442 of 5,143 frames were exact duplicates** (7 per 25 frames, corresponding to 3,701 unique physical Super 8 frames at 17.99 fps). Removing duplicates first prevents identical grain on adjacent video frames from fooling motion estimation and temporal denoisers.
3. **Pinhole Despiking & $G$-Layer-Verified Vertical Scratch Inpainting**: Isolated single-frame emulsion blisters are suppressed with a hollow-ring median filter. Deep continuous vertical scratches (up to ~84 px wide, e.g., at `02:25`) are detected strictly from physical column anomalies in the **signal-free Green layer $G$**—guaranteeing zero false positives on bright vertical scene edges (such as white wedding dress sleeves).
4. **15-Second Rolling Base-Fog Flat-Field, Scene-Cut Detection & Gate Stabilization**: A rolling interquartile mean across $\pm 135$ unique frames removes uneven coil-fog and sprocket-edge density burn; automatic cut detection keeps temporal integration strictly within each camera shot; Gaussian trajectory smoothing removes sprocket-gate / handheld jitter while preserving intentional pans.
5. **Anti-Hallucination Patch Motion-Compensated Winsorized Fusion**: Motion vectors are estimated exclusively on strongly band-pass-filtered pyramids with large overlapping patches (`25×25` at `256×192` → `512×384`), making it mathematically impossible for optical flow to lock onto random high-frequency grain. Occlusion-gated bilateral weights and Winsorized temporal clamping eliminate ghosting and single-frame dust specks.
6. **Organic Grain Preservation vs. Over-Smoothing**: Empirically, preserving fine uncorrelated 8mm film grain via tight `±3` frame temporal fusion with **zero spatial blur** (`sharp_grain`) produces dramatically sharper, more recognizable facial features than aggressive spatial Wiener/Guided denoising (`smooth`):

![Organic Grain vs Smooth Profile (03:10 Zoom)](assets/grain_vs_smooth_03m10s.jpg)
*Zoomed detail at 03:10 comparing `smooth` (left) vs. `sharp_grain` (right). Keeping organic film grain preserves eye, smile, collar, and fabric micro-contrast without waxy blurring.*

7. **Shot-Consistent Filmic Tone Mapping & Optional 2-Layer Dichromatic Chroma**: Smooth per-shot percentile tracking prevents brightness pumping. In bright daylight exteriors, a weak surviving orthogonal dye difference $C_2 = (G - \alpha B) - \beta S_1$ (`>25σ` significance) optionally drives a subtle, SNR-gated physical two-layer tint (`restored_dichromatic_*.mp4`).

---

## Notes & Recommendations for Film Scanning Labs

Special thanks to **Film Rescue Europe** for carefully processing this 36-year-old physical film and delivering an **unclipped 10-bit ProRes 422 HQ color scan** (`Y ∈ [57, 849]`)—without that unclipped RGB headroom, recovery would have been impossible.

For cine labs encountering similarly fogged/reticulated aged color-reversal rolls (Agfachrome / Moviechrome, Ektachrome, etc.), three small workflow adjustments could unlock even cleaner results directly at the scanner:

1. **Noise-Subtracted / Channel-Isolated B&W Rescue Pass**: When one emulsion layer survives under heavy fog, generating the monochrome deliverable from the optimal noise-cancelled channel projection ($R - w_G G - w_B B$, auto-calibrated on frame differences) instead of Rec. 709 luminance can recover footage that otherwise looks completely destroyed.
2. **4:4:4 RGB Capture (ProRes 4444 / 12-bit DPX) or Narrow-Band Red LED Pass**: ProRes 4:2:2 horizontally subsamples `Cb/Cr` 2:1, limiting pixel-exact cross-channel cancellation above horizontal Nyquist/2. Capturing badly reticulated reels in 4:4:4 RGB enables full-bandwidth cancellation across the entire horizontal spectrum.
3. **Native Physical Frame-Rate Delivery (1:1 Scan-to-Frame)**: Exporting native 18 fps (or 16 / 24 fps) without duplicated telecine frames in 25/30 fps containers dramatically improves downstream temporal denoising (DaVinci Resolve, Neat Video, or this engine).

---

## Quickstart

### Requirements
- **FFmpeg & FFprobe** in `PATH`
- **C++17 compiler with OpenMP** (`g++` on Linux, `g++` or `clang++` with `libomp` on macOS)
- **Single-precision FFTW3 shared library (`libfftw3f`)** — loaded dynamically via `dlopen` (no `-devel` headers needed!):
  - Fedora / RHEL: `sudo dnf install ffmpeg gcc-c++ fftw-libs-single`
  - Ubuntu / Debian: `sudo apt install ffmpeg g++ libfftw3-single3`
  - macOS (Homebrew): `brew install ffmpeg gcc fftw`
- **Python 3.9+** (standard library only; zero `pip` packages required)

### Run on Your Own Film Scan
```bash
# 1. Fast 5-second test clip around 01:10 (compiles engine automatically):
python3 restore.py \
  --input "/path/to/color_scan.mov" \
  --output-dir ./test_out \
  --profile sharp_grain \
  --clip-start 69.5 --clip-duration 5.0

# 2. Full-reel restoration (auto-detects resolution, FPS, and duration):
python3 restore.py \
  --input "/path/to/color_scan.mov" \
  --output-dir ./restored_out \
  --profile sharp_grain

# 3. Full restoration + synchronized 3-panel comparison against a B&W scan:
python3 restore.py \
  --input "/path/to/color_scan.mov" \
  --compare-bw "/path/to/bw_scan.mov" \
  --output-dir ./restored_out \
  --profile sharp_grain
```

### Available Texture Profiles (`--profile`)
| Profile | Temporal Window | Spatial Filter | Best For |
| :--- | :---: | :--- | :--- |
| **`sharp_grain`** *(default)* | `±3` unique frames | Zero spatial blur (optical ceiling roll-off only) | **Maximum facial recognition & authentic 8mm cinema grain** |
| **`balanced_grain`** | `±3` unique frames | Flat passband to 135 cyc/frame, gentle HF roll-off | Slightly calmer background grain while keeping sharp faces |
| **`smooth`** | `±6` unique frames | Empirical isotropic 2D Wiener + Guided Filter (`r=2`) | Very dark / noisy indoor reels or maximum smoothness |
| **`raw_3f_grain`** | `±1` unique frame | Zero spatial blur | Minimal temporal smoothing / heavy raw film texture |

### Outputs Produced
- `restored_native_fps_<profile>.mp4` — Judder-free deduplicated native frame-rate master (e.g., 18 fps, exact original duration).
- `restored_sync_fps_<profile>.mp4` — Frame-for-frame synchronized master at the input scan's exact FPS (drop directly onto a DaVinci Resolve / Premiere timeline aligned 1:1 with the original ProRes scans for before/after wipe transitions).
- `restored_dichromatic_<profile>.mp4` — Experimental 2-emulsion-layer physical color hint version.
- `shot_catalog.csv` & `frame_map.csv` — Automatic per-shot SNR catalog and exact duplicate-frame cadence map.

### Manual Build (Optional)
```bash
make
./build/restore_engine --help
```
*(If your working directory resides on a `noexec` NAS mount, `restore.py` automatically compiles into `~/.cache/super8-crosslayer-rescue/build/`, or pass `--build-dir /path/to/exec/dir`.)*

---

## Credits & Acknowledgments

- **Film Rescue Europe**: For carefully developing this 36-year-old Agfa Moviechrome 40 Super 8 cartridge (Order #3125) and delivering an unclipped 10-bit ProRes 422 HQ color scan—preserving the full RGB headroom that made recovery possible.
- **Google Antigravity (Orchestrator + Gemini 4 Carbon + Gemini 4 Neon)**: The statistical/sensitometric diagnosis of the raw scan, the discovery of the 93.21% cross-layer reticulation cancellation and 18→25 fps duplicate-frame cadence, and the complete C++17/Python restoration codebase and documentation were researched, designed, and implemented with **Google Antigravity** using **Orchestrator**, **Gemini 4 Carbon**, and **Gemini 4 Neon**. Importantly, the resulting restoration algorithm itself runs 100% locally using deterministic classical signal processing (FFTW3 + motion-compensated temporal fusion) with zero generative AI touching the film frames.

---

## License
MIT License — see [LICENSE](LICENSE). Free for personal, archival, and commercial film-laboratory use.
