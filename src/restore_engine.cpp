// Super 8 Cross-Layer Emulsion Rescue — Mathematical Signal Extraction & Restoration Engine
// Strictly non-generative physics-based pipeline (zero AI hallucination):
//   1. Global 2D-FFT cross-spectral noise cancellation (R - W_G(kx,ky)*G - W_B(kx,ky)*B)
//   2. Exact inverse-telecine duplicate-frame deduplication (e.g., 25 fps -> native 18 fps)
//   3. Single-frame emulsion pinhole despiking & G-layer-verified vertical scratch inpainting
//   4. 15-second rolling base-fog flat-fielding, scene-cut detection & gate stabilization
//   5. Coarse-to-fine large-patch motion-compensated Winsorized Bilateral-Wiener fusion
//   6. Shot-adaptive radially isotropic 2D Spatial Wiener filter OR organic grain profiles
//   7. Shot-consistent filmic tone mapping & optional 2-emulsion-layer dichromatic chroma

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <sstream>
#include <string>
#include <vector>

namespace {

// Runtime frame geometry (defaults to 2048x1536 @ 25 fps; overridden via --width/--height/--fps/--duration)
int W_FULL = 2048;
int H_FULL = 1536;
int N_FULL = 2048 * 1536;
int CW_FULL = 2048 / 2 + 1;
int CN_FULL = 1536 * (2048 / 2 + 1);

int W_H = 1024;
int H_H = 768;
int N_H = 1024 * 768;
int CW_H = 1024 / 2 + 1;
int CN_H = 768 * (1024 / 2 + 1);

double IN_FPS = 25.0;
double DURATION_SEC = 205.72;

void init_geom(int w, int h, double fps, double dur) {
    W_FULL = std::max(64, w & ~1);
    H_FULL = std::max(64, h & ~1);
    N_FULL = W_FULL * H_FULL;
    CW_FULL = W_FULL / 2 + 1;
    CN_FULL = H_FULL * CW_FULL;

    W_H = std::max(64, (W_FULL / 2) & ~1);
    H_H = std::max(64, (H_FULL / 2) & ~1);
    N_H = W_H * H_H;
    CW_H = W_H / 2 + 1;
    CN_H = H_H * CW_H;

    IN_FPS = (fps > 1.0) ? fps : 25.0;
    DURATION_SEC = (dur > 1.0) ? dur : 205.72;
}

constexpr int W_512 = 512;
constexpr int H_512 = 384;
constexpr int N_512 = W_512 * H_512;

constexpr int W_256 = 256;
constexpr int H_256 = 192;
constexpr int N_256 = W_256 * H_256;

constexpr int W_128 = 128;
constexpr int H_128 = 96;
constexpr int N_128 = W_128 * H_128;

constexpr int W_64 = 64;
constexpr int H_64 = 48;
constexpr int N_64 = W_64 * H_64;

constexpr int FBINS = 32;
constexpr float SCALE_I16 = 4.0f;
constexpr float INV_SCALE_I16 = 1.0f / SCALE_I16;

struct cpx {
    float r;
    float i;
};

struct FFTW {
    using plan_r2c_t = void* (*)(int, int, float*, cpx*, unsigned);
    using plan_c2r_t = void* (*)(int, int, cpx*, float*, unsigned);
    using exec_r2c_t = void (*)(void*, float*, cpx*);
    using exec_c2r_t = void (*)(void*, cpx*, float*);
    using destroy_t = void (*)(void*);

    void* lib = nullptr;
    plan_r2c_t plan_r2c = nullptr;
    plan_c2r_t plan_c2r = nullptr;
    exec_r2c_t exec_r2c = nullptr;
    exec_c2r_t exec_c2r = nullptr;
    destroy_t destroy = nullptr;

    void* p_r2c_full = nullptr;
    void* p_c2r_full = nullptr;
    void* p_r2c_half = nullptr;
    void* p_c2r_half = nullptr;

    bool init() {
        std::vector<std::string> candidates;
        if (const char* env_lib = std::getenv("FFTW3F_LIB")) {
            if (*env_lib) candidates.emplace_back(env_lib);
        }
        candidates.insert(candidates.end(), {
            "libfftw3f.so.3",
            "libfftw3f.so",
            "/usr/lib64/libfftw3f.so.3",
            "/usr/lib/x86_64-linux-gnu/libfftw3f.so.3",
            "/usr/lib/aarch64-linux-gnu/libfftw3f.so.3",
            "libfftw3f.3.dylib",
            "/opt/homebrew/lib/libfftw3f.3.dylib",
            "/usr/local/lib/libfftw3f.3.dylib",
        });
        for (const auto& path : candidates) {
            lib = dlopen(path.c_str(), RTLD_NOW);
            if (lib) break;
        }
        if (!lib) {
            std::fprintf(stderr,
                "ERROR: could not load single-precision FFTW3 (libfftw3f).\n"
                "Install it via:\n"
                "  Fedora/RHEL:   sudo dnf install fftw-libs-single\n"
                "  Ubuntu/Debian: sudo apt install libfftw3-single3\n"
                "  macOS:         brew install fftw\n"
                "Or set FFTW3F_LIB=/path/to/libfftw3f.so.3\n");
            return false;
        }
        plan_r2c = (plan_r2c_t)dlsym(lib, "fftwf_plan_dft_r2c_2d");
        plan_c2r = (plan_c2r_t)dlsym(lib, "fftwf_plan_dft_c2r_2d");
        exec_r2c = (exec_r2c_t)dlsym(lib, "fftwf_execute_dft_r2c");
        exec_c2r = (exec_c2r_t)dlsym(lib, "fftwf_execute_dft_c2r");
        destroy = (destroy_t)dlsym(lib, "fftwf_destroy_plan");
        if (!plan_r2c || !plan_c2r || !exec_r2c || !exec_c2r || !destroy) {
            std::fprintf(stderr, "ERROR: missing FFTW3f symbols\n");
            return false;
        }
        // Always plan strictly on main thread with FFTW_ESTIMATE (64U)
        constexpr unsigned FFTW_ESTIMATE = 64U;
        std::vector<float> dr_full(N_FULL, 0.0f);
        std::vector<cpx> dc_full(CN_FULL);
        p_r2c_full = plan_r2c(H_FULL, W_FULL, dr_full.data(), dc_full.data(), FFTW_ESTIMATE);
        p_c2r_full = plan_c2r(H_FULL, W_FULL, dc_full.data(), dr_full.data(), FFTW_ESTIMATE);

        std::vector<float> dr_half(N_H, 0.0f);
        std::vector<cpx> dc_half(CN_H);
        p_r2c_half = plan_r2c(H_H, W_H, dr_half.data(), dc_half.data(), FFTW_ESTIMATE);
        p_c2r_half = plan_c2r(H_H, W_H, dc_half.data(), dr_half.data(), FFTW_ESTIMATE);
        return p_r2c_full && p_c2r_full && p_r2c_half && p_c2r_half;
    }

    ~FFTW() {
        if (destroy) {
            if (p_r2c_full) destroy(p_r2c_full);
            if (p_c2r_full) destroy(p_c2r_full);
            if (p_r2c_half) destroy(p_r2c_half);
            if (p_c2r_half) destroy(p_c2r_half);
        }
        if (lib) dlclose(lib);
    }
};

void area_downsample_f(const float* src, int sw, int sh, float* dst, int dw, int dh) {
    for (int y = 0; y < dh; ++y) {
        int y0 = (y * sh) / dh;
        int y1 = std::max(y0 + 1, ((y + 1) * sh) / dh);
        for (int x = 0; x < dw; ++x) {
            int x0 = (x * sw) / dw;
            int x1 = std::max(x0 + 1, ((x + 1) * sw) / dw);
            double sum = 0.0;
            int cnt = 0;
            for (int yy = y0; yy < y1; ++yy) {
                const float* row = src + yy * sw;
                for (int xx = x0; xx < x1; ++xx) {
                    sum += row[xx];
                    cnt++;
                }
            }
            dst[y * dw + x] = float(sum / std::max(1, cnt));
        }
    }
}

struct CalibData {
    float wG[FBINS * FBINS];
    float wB[FBINS * FBINS];
    float noiseP[FBINS * FBINS]; // residual noise power per bin (normalized per pixel^2)
    float wG_mid = 0.65f;
    float wB_mid = 0.08f;
    float noise_reduction_pct = 0.0f;
    float alpha_GB = 0.985f; // optimal G - alpha*B noise cancellation factor for C2
};

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline int clampi(int x, int lo, int hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline float bilerp_grid(const float* grid, int bw, int bh, float fx, float fy) {
    fx = clampf(fx, 0.0f, float(bw - 1));
    fy = clampf(fy, 0.0f, float(bh - 1));
    int x0 = int(fx), y0 = int(fy);
    int x1 = std::min(x0 + 1, bw - 1);
    int y1 = std::min(y0 + 1, bh - 1);
    float tx = fx - x0, ty = fy - y0;
    float v00 = grid[y0 * bw + x0];
    float v10 = grid[y0 * bw + x1];
    float v01 = grid[y1 * bw + x0];
    float v11 = grid[y1 * bw + x1];
    return (1.0f - ty) * ((1.0f - tx) * v00 + tx * v10) + ty * ((1.0f - tx) * v01 + tx * v11);
}

inline float sample_bilinear(const float* img, int w, int h, float fx, float fy) {
    fx = clampf(fx, 0.0f, float(w - 1));
    fy = clampf(fy, 0.0f, float(h - 1));
    int x0 = int(fx), y0 = int(fy);
    int x1 = std::min(x0 + 1, w - 1);
    int y1 = std::min(y0 + 1, h - 1);
    float tx = fx - x0, ty = fy - y0;
    const float* r0 = img + y0 * w;
    const float* r1 = img + y1 * w;
    return (1.0f - ty) * ((1.0f - tx) * r0[x0] + tx * r0[x1]) +
           ty * ((1.0f - tx) * r1[x0] + tx * r1[x1]);
}

inline float sample_bilinear_i16(const int16_t* img, int w, int h, float fx, float fy) {
    fx = clampf(fx, 0.0f, float(w - 1));
    fy = clampf(fy, 0.0f, float(h - 1));
    int x0 = int(fx), y0 = int(fy);
    int x1 = std::min(x0 + 1, w - 1);
    int y1 = std::min(y0 + 1, h - 1);
    float tx = fx - x0, ty = fy - y0;
    const int16_t* r0 = img + y0 * w;
    const int16_t* r1 = img + y1 * w;
    float v = (1.0f - ty) * ((1.0f - tx) * r0[x0] + tx * r0[x1]) +
              ty * ((1.0f - tx) * r1[x0] + tx * r1[x1]);
    return v * INV_SCALE_I16;
}

inline float cubic_weight(float t) {
    float a = std::fabs(t);
    if (a <= 1.0f) return (1.5f * a - 2.5f) * a * a + 1.0f;
    if (a < 2.0f) return ((-0.5f * a + 2.5f) * a - 4.0f) * a + 2.0f;
    return 0.0f;
}

inline float sample_bicubic(const float* img, int w, int h, float fx, float fy) {
    int ix = int(std::floor(fx));
    int iy = int(std::floor(fy));
    float tx = fx - ix;
    float ty = fy - iy;
    float sum = 0.0f;
    float wsum = 0.0f;
    for (int dy = -1; dy <= 2; ++dy) {
        int yy = clampi(iy + dy, 0, h - 1);
        float wy = cubic_weight(dy - ty);
        const float* row = img + yy * w;
        for (int dx = -1; dx <= 2; ++dx) {
            int xx = clampi(ix + dx, 0, w - 1);
            float wxy = wy * cubic_weight(dx - tx);
            sum += wxy * row[xx];
            wsum += wxy;
        }
    }
    return wsum > 0.0f ? sum / wsum : 0.0f;
}

void gaussian_blur_sep(const float* src, float* dst, int w, int h, float sigma) {
    int rad = std::max(1, int(std::ceil(sigma * 3.0f)));
    std::vector<float> ker(2 * rad + 1);
    float ksum = 0.0f;
    for (int i = -rad; i <= rad; ++i) {
        float v = std::exp(-0.5f * (i * i) / (sigma * sigma));
        ker[i + rad] = v;
        ksum += v;
    }
    for (float& v : ker) v /= ksum;

    std::vector<float> tmp(w * h);
    for (int y = 0; y < h; ++y) {
        const float* srow = src + y * w;
        float* trow = tmp.data() + y * w;
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int k = -rad; k <= rad; ++k) {
                int xx = clampi(x + k, 0, w - 1);
                acc += ker[k + rad] * srow[xx];
            }
            trow[x] = acc;
        }
    }
    for (int y = 0; y < h; ++y) {
        float* drow = dst + y * w;
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int k = -rad; k <= rad; ++k) {
                int yy = clampi(y + k, 0, h - 1);
                acc += ker[k + rad] * tmp[yy * w + x];
            }
            drow[x] = acc;
        }
    }
}

void box_mean_integral(const float* src, float* dst, int w, int h, int rad) {
    // O(1) separable box mean
    std::vector<double> integ((w + 1) * (h + 1), 0.0);
    for (int y = 0; y < h; ++y) {
        double row_sum = 0.0;
        for (int x = 0; x < w; ++x) {
            row_sum += src[y * w + x];
            integ[(y + 1) * (w + 1) + (x + 1)] = integ[y * (w + 1) + (x + 1)] + row_sum;
        }
    }
    for (int y = 0; y < h; ++y) {
        int y0 = std::max(0, y - rad);
        int y1 = std::min(h - 1, y + rad);
        for (int x = 0; x < w; ++x) {
            int x0 = std::max(0, x - rad);
            int x1 = std::min(w - 1, x + rad);
            double sum = integ[(y1 + 1) * (w + 1) + (x1 + 1)]
                       - integ[y0 * (w + 1) + (x1 + 1)]
                       - integ[(y1 + 1) * (w + 1) + x0]
                       + integ[y0 * (w + 1) + x0];
            int cnt = (y1 - y0 + 1) * (x1 - x0 + 1);
            dst[y * w + x] = float(sum / cnt);
        }
    }
}

// Fast O(1) Guided Filter (self-guided)
void guided_filter_self(const float* I, float* out, int w, int h, int rad, float eps) {
    std::vector<float> mean_I(w * h), II(w * h), mean_II(w * h);
    for (int i = 0; i < w * h; ++i) II[i] = I[i] * I[i];
    box_mean_integral(I, mean_I.data(), w, h, rad);
    box_mean_integral(II.data(), mean_II.data(), w, h, rad);

    std::vector<float> a(w * h), b(w * h);
    for (int i = 0; i < w * h; ++i) {
        float var_I = std::max(0.0f, mean_II[i] - mean_I[i] * mean_I[i]);
        a[i] = var_I / (var_I + eps);
        b[i] = (1.0f - a[i]) * mean_I[i];
    }
    std::vector<float> mean_a(w * h), mean_b(w * h);
    box_mean_integral(a.data(), mean_a.data(), w, h, rad);
    box_mean_integral(b.data(), mean_b.data(), w, h, rad);
    for (int i = 0; i < w * h; ++i) {
        out[i] = mean_a[i] * I[i] + mean_b[i];
    }
}

float estimate_noise_std_diff(const float* img, int w, int h) {
    std::vector<float> diffs;
    diffs.reserve((w * h) / 16);
    for (int y = 16; y < h - 16; y += 4) {
        const float* row = img + y * w;
        for (int x = 16; x < w - 16; x += 4) {
            diffs.push_back(std::fabs(row[x + 1] - row[x]));
        }
    }
    if (diffs.empty()) return 1.0f;
    size_t mid = diffs.size() / 2;
    std::nth_element(diffs.begin(), diffs.begin() + mid, diffs.end());
    return diffs[mid] / (0.6745f * 1.41421356f);
}

// Single-frame pinhole despiking using O(1) integral hollow ring (15x15 minus 5x5)
void despike_pinholes(float* S, const float* G, int w, int h) {
    float sig_S = std::max(1.0f, estimate_noise_std_diff(S, w, h));
    float sig_G = std::max(1.0f, estimate_noise_std_diff(G, w, h));

    auto compute_ring = [&](const float* src, std::vector<float>& ring) {
        std::vector<double> integ((w + 1) * (h + 1), 0.0);
        for (int y = 0; y < h; ++y) {
            double rsum = 0.0;
            for (int x = 0; x < w; ++x) {
                rsum += src[y * w + x];
                integ[(y + 1) * (w + 1) + (x + 1)] = integ[y * (w + 1) + (x + 1)] + rsum;
            }
        }
        ring.resize(w * h);
        for (int y = 0; y < h; ++y) {
            int y0o = std::max(0, y - 7), y1o = std::min(h - 1, y + 7);
            int y0i = std::max(0, y - 2), y1i = std::min(h - 1, y + 2);
            for (int x = 0; x < w; ++x) {
                int x0o = std::max(0, x - 7), x1o = std::min(w - 1, x + 7);
                int x0i = std::max(0, x - 2), x1i = std::min(w - 1, x + 2);
                double so = integ[(y1o + 1) * (w + 1) + (x1o + 1)]
                          - integ[y0o * (w + 1) + (x1o + 1)]
                          - integ[(y1o + 1) * (w + 1) + x0o]
                          + integ[y0o * (w + 1) + x0o];
                double si = integ[(y1i + 1) * (w + 1) + (x1i + 1)]
                          - integ[y0i * (w + 1) + (x1i + 1)]
                          - integ[(y1i + 1) * (w + 1) + x0i]
                          + integ[y0i * (w + 1) + x0i];
                int cnt = (y1o - y0o + 1) * (x1o - x0o + 1) - (y1i - y0i + 1) * (x1i - x0i + 1);
                ring[y * w + x] = float((so - si) / std::max(1, cnt));
            }
        }
    };

    std::vector<float> ring_S, ring_G;
    compute_ring(S, ring_S);
    compute_ring(G, ring_G);

    for (int i = 0; i < w * h; ++i) {
        float dS = std::fabs(S[i] - ring_S[i]);
        float dG = std::fabs(G[i] - ring_G[i]);
        if (dS > 4.0f * sig_S || (dS > 3.2f * sig_S && dG > 3.2f * sig_G)) {
            S[i] = ring_S[i];
        }
    }
}

// Vertical physical emulsion scratch detection & inpainting on 1024x768
void clean_vertical_scratches(float* S, const float* G, int w, int h, std::vector<uint8_t>& mask) {
    mask.assign(w, 0);
    std::vector<float> col_G(w);
    std::vector<float> tmp(64);

    for (int x = 0; x < w; ++x) {
        for (int k = 0; k < 64; ++k) {
            int y = (k * (h - 1)) / 63;
            tmp[k] = G[y * w + x];
        }
        std::nth_element(tmp.begin(), tmp.begin() + 32, tmp.end());
        col_G[x] = tmp[32];
    }

    auto running_median_141 = [&](const std::vector<float>& in) {
        std::vector<float> out(w);
        std::vector<float> win;
        win.reserve(141);
        for (int x = 0; x < w; ++x) {
            win.clear();
            int x0 = std::max(0, x - 70);
            int x1 = std::min(w - 1, x + 70);
            for (int j = x0; j <= x1; ++j) win.push_back(in[j]);
            size_t m = win.size() / 2;
            std::nth_element(win.begin(), win.begin() + m, win.end());
            out[x] = win[m];
        }
        return out;
    };

    auto bg_G = running_median_141(col_G);

    std::vector<float> dev_G(w), abs_G;
    abs_G.reserve(w);
    for (int x = 0; x < w; ++x) {
        dev_G[x] = col_G[x] - bg_G[x];
        if (x >= 32 && x < w - 32) {
            abs_G.push_back(std::fabs(dev_G[x]));
        }
    }
    std::nth_element(abs_G.begin(), abs_G.begin() + abs_G.size() / 2, abs_G.end());
    float mad_G = std::max(15.0f, abs_G[abs_G.size() / 2] * 1.4826f);

    std::vector<uint8_t> raw_flag(w, 0);
    for (int x = 12; x < w - 12; ++x) {
        // Trigger strictly on physical emulsion damage visible in the signal-free Green channel G
        // so bright vertical scene edges (e.g. white wedding dress sleeve) never false-trigger!
        bool g_anom = std::fabs(dev_G[x]) > 2.6f * mad_G;
        if (g_anom) {
            int persist_g = 0;
            float sign_g = dev_G[x] >= 0 ? 1.0f : -1.0f;
            for (int seg = 0; seg < 16; ++seg) {
                int y0 = (seg * h) / 16;
                int y1 = ((seg + 1) * h) / 16;
                double sg = 0, sgl = 0;
                int cnt = 0;
                int xl = std::max(0, x - 56), xr = std::min(w - 1, x + 56);
                for (int y = y0; y < y1; y += 2) {
                    sg += G[y * w + x];
                    sgl += 0.5 * (G[y * w + xl] + G[y * w + xr]);
                    cnt++;
                }
                if (((sg - sgl) / cnt) * sign_g > 1.6f * mad_G) persist_g++;
            }
            if (persist_g >= 8) raw_flag[x] = 1;
        }
    }

    // Group contiguous runs, accept width <= 84 px, bridge tiny 3-px gaps, dilate by +-6 px
    for (int x = 1; x < w - 3; ++x) {
        if (!raw_flag[x] && raw_flag[x - 1] && (raw_flag[x + 1] || raw_flag[x + 2] || raw_flag[x + 3])) raw_flag[x] = 1;
    }

    int x = 0;
    while (x < w) {
        if (!raw_flag[x]) {
            x++;
            continue;
        }
        int x0 = x;
        while (x < w && raw_flag[x]) x++;
        int x1 = x - 1;
        int width = x1 - x0 + 1;
        if (width <= 84) {
            int d0 = std::max(6, x0 - 6);
            int d1 = std::min(w - 7, x1 + 6);
            for (int j = d0; j <= d1; ++j) mask[j] = 1;
        }
    }

    // Inpaint contiguous masked intervals
    x = 0;
    while (x < w) {
        if (!mask[x]) {
            x++;
            continue;
        }
        int xL = x;
        while (x < w && mask[x]) x++;
        int xR = x - 1;
        if (xL < 6 || xR > w - 7) continue;
        int span = xR - xL + 1;

        // Measure peak G anomaly inside interval to determine physical scratch severity
        float max_z = 0.0f;
        for (int j = xL; j <= xR; ++j) {
            max_z = std::max(max_z, std::fabs(dev_G[j]) / mad_G);
        }
        float alpha_base = clampf((max_z - 2.0f) / 3.5f, 0.45f, 0.98f);

        // Compute left/right smooth anchor profiles (with light vertical smoothing so sharp_grain has zero horizontal banding!)
        std::vector<float> L_raw(h), R_raw(h), L_ref(h), R_ref(h);
        for (int y = 0; y < h; ++y) {
            const float* row = S + y * w;
            L_raw[y] = 0.20f * (row[xL - 5] + row[xL - 4] + row[xL - 3] + row[xL - 2] + row[xL - 1]);
            R_raw[y] = 0.20f * (row[xR + 1] + row[xR + 2] + row[xR + 3] + row[xR + 4] + row[xR + 5]);
        }
        for (int y = 0; y < h; ++y) {
            float sl = 0.0f, sr = 0.0f;
            int cnt = 0;
            for (int dy = -4; dy <= 4; ++dy) {
                int yy = clampi(y + dy, 0, h - 1);
                sl += L_raw[yy];
                sr += R_raw[yy];
                cnt++;
            }
            L_ref[y] = sl / cnt;
            R_ref[y] = sr / cnt;
        }

        std::vector<float> diff_col(h), bias_col(h);
        for (int j = xL; j <= xR; ++j) {
            float t = float(j - (xL - 1)) / float(span + 1);
            // Smooth feathering near interval boundaries
            float edge_dist = std::min(float(j - xL + 1), float(xR - j + 1));
            float feather = clampf(edge_dist / 3.0f, 0.0f, 1.0f);
            float alpha = alpha_base * feather;
            for (int y = 0; y < h; ++y) {
                float interp = (1.0f - t) * L_ref[y] + t * R_ref[y];
                diff_col[y] = S[y * w + j] - interp;
            }
            // 1D vertical box blur (radius 32) for slow scratch density profile
            std::vector<double> ps(h + 1, 0.0);
            for (int y = 0; y < h; ++y) ps[y + 1] = ps[y] + diff_col[y];
            for (int y = 0; y < h; ++y) {
                int y0 = std::max(0, y - 32), y1 = std::min(h - 1, y + 32);
                bias_col[y] = float((ps[y1 + 1] - ps[y0]) / (y1 - y0 + 1));
            }
            for (int y = 0; y < h; ++y) {
                float interp = (1.0f - t) * L_ref[y] + t * R_ref[y];
                float debias = S[y * w + j] - bias_col[y] * feather;
                S[y * w + j] = (1.0f - alpha) * debias + alpha * interp;
            }
        }
    }
}

bool save_calib(const std::string& path, const CalibData& c) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&c), sizeof(CalibData));
    return ofs.good();
}

bool load_calib(const std::string& path, CalibData& c) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    ifs.read(reinterpret_cast<char*>(&c), sizeof(CalibData));
    return ifs.good();
}

void write_pgm16(const std::string& path, const uint16_t* img, int w, int h) {
    std::ofstream ofs(path, std::ios::binary);
    ofs << "P5\n" << w << " " << h << "\n65535\n";
    std::vector<uint8_t> buf(w * h * 2);
    for (int i = 0; i < w * h; ++i) {
        buf[2 * i] = uint8_t(img[i] >> 8);
        buf[2 * i + 1] = uint8_t(img[i] & 0xFF);
    }
    ofs.write(reinterpret_cast<const char*>(buf.data()), buf.size());
}

void write_ppm8(const std::string& path, const uint8_t* rgb, int w, int h) {
    std::ofstream ofs(path, std::ios::binary);
    ofs << "P6\n" << w << " " << h << "\n255\n";
    ofs.write(reinterpret_cast<const char*>(rgb), size_t(w) * h * 3);
}

// Phase A: Global 2D Cross-Spectral Calibration
int run_calibrate(const std::string& color_mov, const std::string& calib_path) {
    FFTW fftw;
    if (!fftw.init()) return 1;

    std::vector<double> sRR(FBINS * FBINS, 0.0);
    std::vector<double> sGG(FBINS * FBINS, 1e-3);
    std::vector<double> sBB(FBINS * FBINS, 1e-3);
    std::vector<double> sGB(FBINS * FBINS, 0.0);
    std::vector<double> sRG(FBINS * FBINS, 0.0);
    std::vector<double> sRB(FBINS * FBINS, 0.0);
    std::vector<double> bin_cnt(FBINS * FBINS, 0.0);

    double total_var_R = 0.0;
    double alpha_num = 0.0, alpha_den = 0.0;
    int used_pairs = 0;

    std::vector<uint16_t> raw_f(N_FULL * 3);
    std::vector<float> R0(N_FULL), G0(N_FULL), B0(N_FULL);
    std::vector<float> dR(N_FULL), dG(N_FULL), dB(N_FULL);
    std::vector<cpx> fR(CN_FULL), fG(CN_FULL), fB(CN_FULL);

    const int n_samples = std::min(25, std::max(6, int(DURATION_SEC / 6.0)));
    const double t_start = std::min(5.0, DURATION_SEC * 0.03);
    const double t_end = std::max(t_start + 1.0, DURATION_SEC * 0.95);
    for (int s = 0; s < n_samples; ++s) {
        double frac = (n_samples > 1) ? double(s) / double(n_samples - 1) : 0.5;
        double sec_d = t_start + frac * (t_end - t_start);
        char ts[32];
        std::snprintf(ts, sizeof(ts), "%.3f", sec_d);
        std::string cmd = "ffmpeg -hide_banner -loglevel error -ss " + std::string(ts) +
                          " -i \"" + color_mov +
                          "\" -frames:v 4 -f rawvideo -pix_fmt rgb48le -";
        FILE* pipe = popen(cmd.c_str(), "r");
        if (!pipe) continue;

        bool have_first = false;
        bool have_pair = false;
        std::vector<uint16_t> prev_f;
        for (int f = 0; f < 4; ++f) {
            if (std::fread(raw_f.data(), 2, N_FULL * 3, pipe) != size_t(N_FULL * 3)) break;
            if (!have_first) {
                prev_f = raw_f;
                have_first = true;
            } else if (!have_pair) {
                double mae = 0.0;
                int cnt = 0;
                for (int k = 0; k < N_FULL * 3; k += 997) {
                    mae += std::abs(int(raw_f[k]) - int(prev_f[k]));
                    cnt++;
                }
                mae /= cnt;
                if (mae > 500.0) {
                    // Check not a scene cut using 128x96 area-binned approximate cyan signal S = R - 0.65*G - 0.08*B
                    std::vector<double> s0(N_128, 0.0), s1(N_128, 0.0);
                    double m0 = 0, m1 = 0;
                    for (int y = 0; y < H_128; ++y) {
                        int y0 = (y * H_FULL) / H_128;
                        int y1 = std::max(y0 + 1, ((y + 1) * H_FULL) / H_128);
                        int step_y = std::max(1, (y1 - y0) / 4);
                        for (int x = 0; x < W_128; ++x) {
                            int x0 = (x * W_FULL) / W_128;
                            int x1 = std::max(x0 + 1, ((x + 1) * W_FULL) / W_128);
                            int step_x = std::max(1, (x1 - x0) / 4);
                            double v0 = 0, v1 = 0;
                            int bcnt = 0;
                            for (int yy = y0; yy < y1; yy += step_y) {
                                for (int xx = x0; xx < x1; xx += step_x) {
                                    int k = (yy * W_FULL + xx) * 3;
                                    v0 += prev_f[k] - 0.65 * prev_f[k + 1] - 0.08 * prev_f[k + 2];
                                    v1 += raw_f[k] - 0.65 * raw_f[k + 1] - 0.08 * raw_f[k + 2];
                                    bcnt++;
                                }
                            }
                            v0 /= std::max(1, bcnt);
                            v1 /= std::max(1, bcnt);
                            s0[y * W_128 + x] = v0;
                            s1[y * W_128 + x] = v1;
                            m0 += v0;
                            m1 += v1;
                        }
                    }
                    m0 /= N_128;
                    m1 /= N_128;
                    double num = 0, d0 = 0, d1 = 0;
                    for (int i = 0; i < N_128; ++i) {
                        double a = s0[i] - m0, b = s1[i] - m1;
                        num += a * b;
                        d0 += a * a;
                        d1 += b * b;
                    }
                    double r_corr = num / (std::sqrt(d0 * d1) + 1e-9);
                    if (r_corr > 0.08) {
                        for (int k = 0; k < N_FULL; ++k) {
                            dR[k] = float(prev_f[3 * k]) - float(raw_f[3 * k]);
                            dG[k] = float(prev_f[3 * k + 1]) - float(raw_f[3 * k + 1]);
                            dB[k] = float(prev_f[3 * k + 2]) - float(raw_f[3 * k + 2]);
                            total_var_R += double(dR[k]) * dR[k];
                            alpha_num += double(dG[k]) * dB[k];
                            alpha_den += double(dB[k]) * dB[k];
                        }
                        have_pair = true;
                    } else {
                        prev_f = raw_f;
                    }
                }
            }
        }
        pclose(pipe);
        if (!have_pair) continue;

        fftw.exec_r2c(fftw.p_r2c_full, dR.data(), fR.data());
        fftw.exec_r2c(fftw.p_r2c_full, dG.data(), fG.data());
        fftw.exec_r2c(fftw.p_r2c_full, dB.data(), fB.data());

        for (int y = 0; y < H_FULL; ++y) {
            int ky = (y <= H_FULL / 2) ? y : (H_FULL - y);
            int by = std::min(FBINS - 1, (ky * FBINS) / (H_FULL / 2 + 1));
            for (int x = 0; x < CW_FULL; ++x) {
                if (x == 0 && y == 0) continue;
                int bx = std::min(FBINS - 1, (x * FBINS) / CW_FULL);
                int b = by * FBINS + bx;
                int idx = y * CW_FULL + x;
                double mult = (x == 0 || x == W_FULL / 2) ? 1.0 : 2.0;
                cpx r = fR[idx], g = fG[idx], bl = fB[idx];
                sRR[b] += mult * (double(r.r) * r.r + double(r.i) * r.i);
                sGG[b] += mult * (double(g.r) * g.r + double(g.i) * g.i);
                sBB[b] += mult * (double(bl.r) * bl.r + double(bl.i) * bl.i);
                sGB[b] += mult * (double(g.r) * bl.r + double(g.i) * bl.i);
                sRG[b] += mult * (double(r.r) * g.r + double(r.i) * g.i);
                sRB[b] += mult * (double(r.r) * bl.r + double(r.i) * bl.i);
                bin_cnt[b] += mult;
            }
        }
        used_pairs++;
    }

    if (used_pairs == 0) {
        std::fprintf(stderr, "ERROR: no valid calibration frame pairs found!\n");
        return 1;
    }

    CalibData cal{};
    double total_res_var = 0.0;
    double sum_wg_mid = 0.0, sum_wb_mid = 0.0;
    int mid_cnt = 0;
    for (int by = 0; by < FBINS; ++by) {
        for (int bx = 0; bx < FBINS; ++bx) {
            int b = by * FBINS + bx;
            double gg = sGG[b], bb = sBB[b], gb = sGB[b];
            double reg = 1e-4 * (gg + bb) + 1e-6;
            gg += reg;
            bb += reg;
            double det = gg * bb - gb * gb;
            double wg = (sRG[b] * bb - sRB[b] * gb) / det;
            double wb = (sRB[b] * gg - sRG[b] * gb) / det;
            cal.wG[b] = float(wg);
            cal.wB[b] = float(wb);

            double res = sRR[b] + wg * wg * sGG[b] + wb * wb * sBB[b]
                       - 2.0 * wg * sRG[b] - 2.0 * wb * sRB[b] + 2.0 * wg * wb * sGB[b];
            res = std::max(0.0, res);
            total_res_var += res / (double(N_FULL) * N_FULL);
            cal.noiseP[b] = float((0.5 * res / std::max(1.0, bin_cnt[b])) / double(N_FULL));

            if (bx >= 1 && bx <= 4 && by >= 1 && by <= 4) {
                sum_wg_mid += wg;
                sum_wb_mid += wb;
                mid_cnt++;
            }
        }
    }
    cal.wG_mid = float(sum_wg_mid / std::max(1, mid_cnt));
    cal.wB_mid = float(sum_wb_mid / std::max(1, mid_cnt));
    cal.alpha_GB = float(alpha_num / (alpha_den + 1e-9));

    double orig_var = total_var_R / double(N_FULL);
    cal.noise_reduction_pct = float((1.0 - total_res_var / orig_var) * 100.0);

    std::printf("[Calibrate] Used %d frame pairs across reel.\n", used_pairs);
    std::printf("[Calibrate] 2D-FFT cross-spectral noise variance reduction: %.2f%%\n", cal.noise_reduction_pct);
    std::printf("[Calibrate] Low(0,0): wG=%.3f wB=%.3f | Mid(2,2): wG=%.3f wB=%.3f | HighKx(24,4): wG=%.3f wB=%.3f | alpha_GB=%.4f\n",
                cal.wG[0], cal.wB[0], cal.wG_mid, cal.wB_mid,
                cal.wG[4 * FBINS + 24], cal.wB[4 * FBINS + 24], cal.alpha_GB);

    if (!save_calib(calib_path, cal)) {
        std::fprintf(stderr, "ERROR: failed to save %s\n", calib_path.c_str());
        return 1;
    }
    return 0;
}

// Helper: compute aligned correlation on 64x48
void best_shift_64(const float* a, const float* b, int max_shift, int& best_dx, int& best_dy, float& best_r) {
    best_dx = 0;
    best_dy = 0;
    best_r = -1.0f;
    const int margin = max_shift + 3;
    for (int dy = -max_shift; dy <= max_shift; ++dy) {
        for (int dx = -max_shift; dx <= max_shift; ++dx) {
            double sa = 0, sb = 0;
            int cnt = 0;
            for (int y = margin; y < H_64 - margin; ++y) {
                for (int x = margin; x < W_64 - margin; ++x) {
                    sa += a[y * W_64 + x];
                    sb += b[(y + dy) * W_64 + (x + dx)];
                    cnt++;
                }
            }
            double ma = sa / cnt, mb = sb / cnt;
            double num = 0, da = 0, db = 0;
            for (int y = margin; y < H_64 - margin; ++y) {
                for (int x = margin; x < W_64 - margin; ++x) {
                    double va = a[y * W_64 + x] - ma;
                    double vb = b[(y + dy) * W_64 + (x + dx)] - mb;
                    num += va * vb;
                    da += va * va;
                    db += vb * vb;
                }
            }
            float r = float(num / (std::sqrt(da * db) + 1e-9));
            if (r > best_r) {
                best_r = r;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }
}

// Helper: subpixel global translation on 256x192 between a and b (searching around init_dx, init_dy)
void estimate_global_shift_256(const float* a, const float* b, const uint8_t* mask_a, const uint8_t* mask_b,
                               int init_dx, int init_dy, float& out_dx, float& out_dy) {
    const int rad = 5;
    const int margin = 22;
    auto eval_sad = [&](int dx, int dy) -> double {
        double sad = 0.0;
        int cnt = 0;
        for (int y = margin; y < H_256 - margin; y += 2) {
            int yy = y + dy;
            if (yy < 4 || yy >= H_256 - 4) continue;
            for (int x = margin; x < W_256 - margin; x += 2) {
                int xx = x + dx;
                if (xx < 4 || xx >= W_256 - 4) continue;
                if (mask_a[clampi((x * W_H) / W_256, 0, W_H - 1)] || mask_b[clampi((xx * W_H) / W_256, 0, W_H - 1)]) continue;
                sad += std::fabs(a[y * W_256 + x] - b[yy * W_256 + xx]);
                cnt++;
            }
        }
        return cnt > 100 ? sad / cnt : 1e18;
    };

    int bdx = init_dx, bdy = init_dy;
    double best = 1e18;
    for (int dy = init_dy - rad; dy <= init_dy + rad; ++dy) {
        for (int dx = init_dx - rad; dx <= init_dx + rad; ++dx) {
            double c = eval_sad(dx, dy);
            if (c < best) {
                best = c;
                bdx = dx;
                bdy = dy;
            }
        }
    }
    // Parabolic subpixel refinement
    double cl = eval_sad(bdx - 1, bdy), cr = eval_sad(bdx + 1, bdy);
    double cu = eval_sad(bdx, bdy - 1), cd = eval_sad(bdx, bdy + 1);
    double denom_x = 2.0 * (cl - 2.0 * best + cr);
    double denom_y = 2.0 * (cu - 2.0 * best + cd);
    float subx = (denom_x > 1e-6) ? clampf(float((cl - cr) / denom_x), -0.5f, 0.5f) : 0.0f;
    float suby = (denom_y > 1e-6) ? clampf(float((cu - cd) / denom_y), -0.5f, 0.5f) : 0.0f;
    out_dx = bdx + subx;
    out_dy = bdy + suby;
}

// Compute dense smooth 64x48 motion field from u to v (coordinates in W_H x H_H)
void compute_patch_flow(
    const float* u256, const float* v256,
    const float* u512, const float* v512,
    const uint8_t* mask_u, const uint8_t* mask_v,
    float init_gx_H, float init_gy_H,
    std::vector<float>& flow_x, std::vector<float>& flow_y)
{
    // Level 1: 32x24 grid on 256x192 (step 8, patch radius 12 -> 25x25 strided by 2)
    constexpr int G1W = 32, G1H = 24;
    std::vector<float> vx1(G1W * G1H), vy1(G1W * G1H);
    float gx1 = init_gx_H * (float(W_256) / float(W_H));
    float gy1 = init_gy_H * (float(H_256) / float(H_H));

    for (int gy = 0; gy < G1H; ++gy) {
        int cy = gy * 8 + 4;
        for (int gx = 0; gx < G1W; ++gx) {
            int cx = gx * 8 + 4;
            int id0 = int(std::round(gx1));
            int jd0 = int(std::round(gy1));
            float best_cost = 1e30f;
            int bdx = id0, bdy = jd0;

            // Coarse search +-8 step 2, then +-2 step 1
            for (int dy = jd0 - 8; dy <= jd0 + 8; dy += 2) {
                for (int dx = id0 - 8; dx <= id0 + 8; dx += 2) {
                    float sad = 0.0f;
                    int cnt = 0;
                    for (int py = -12; py <= 12; py += 3) {
                        int uy = cy + py, vy = uy + dy;
                        if (uy < 0 || uy >= H_256 || vy < 0 || vy >= H_256) continue;
                        for (int px = -12; px <= 12; px += 3) {
                            int ux = cx + px, vx = ux + dx;
                            if (ux < 0 || ux >= W_256 || vx < 0 || vx >= W_256) continue;
                            if (mask_u[clampi((ux * W_H) / W_256, 0, W_H - 1)] || mask_v[clampi((vx * W_H) / W_256, 0, W_H - 1)]) continue;
                            sad += std::fabs(u256[uy * W_256 + ux] - v256[vy * W_256 + vx]);
                            cnt++;
                        }
                    }
                    if (cnt < 12) continue;
                    float reg = 2.5f * ((dx - gx1) * (dx - gx1) + (dy - gy1) * (dy - gy1));
                    float cost = sad / cnt + reg;
                    if (cost < best_cost) {
                        best_cost = cost;
                        bdx = dx;
                        bdy = dy;
                    }
                }
            }
            int cdx = bdx, cdy = bdy;
            for (int dy = cdy - 2; dy <= cdy + 2; ++dy) {
                for (int dx = cdx - 2; dx <= cdx + 2; ++dx) {
                    float sad = 0.0f;
                    int cnt = 0;
                    for (int py = -12; py <= 12; py += 2) {
                        int uy = cy + py, vy = uy + dy;
                        if (uy < 0 || uy >= H_256 || vy < 0 || vy >= H_256) continue;
                        for (int px = -12; px <= 12; px += 2) {
                            int ux = cx + px, vx = ux + dx;
                            if (ux < 0 || ux >= W_256 || vx < 0 || vx >= W_256) continue;
                            if (mask_u[clampi((ux * W_H) / W_256, 0, W_H - 1)] || mask_v[clampi((vx * W_H) / W_256, 0, W_H - 1)]) continue;
                            sad += std::fabs(u256[uy * W_256 + ux] - v256[vy * W_256 + vx]);
                            cnt++;
                        }
                    }
                    if (cnt < 20) continue;
                    float reg = 2.5f * ((dx - gx1) * (dx - gx1) + (dy - gy1) * (dy - gy1));
                    float cost = sad / cnt + reg;
                    if (cost < best_cost) {
                        best_cost = cost;
                        bdx = dx;
                        bdy = dy;
                    }
                }
            }
            vx1[gy * G1W + gx] = float(bdx);
            vy1[gy * G1W + gx] = float(bdy);
        }
    }

    // 3x3 median + smooth on Level 1
    auto smooth_grid = [](std::vector<float>& g, int gw, int gh) {
        std::vector<float> med(gw * gh), sm(gw * gh);
        float win[9];
        for (int y = 0; y < gh; ++y) {
            for (int x = 0; x < gw; ++x) {
                int n = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    int yy = clampi(y + dy, 0, gh - 1);
                    for (int dx = -1; dx <= 1; ++dx) {
                        int xx = clampi(x + dx, 0, gw - 1);
                        win[n++] = g[yy * gw + xx];
                    }
                }
                std::nth_element(win, win + 4, win + 9);
                med[y * gw + x] = win[4];
            }
        }
        static const float k[3] = {0.25f, 0.5f, 0.25f};
        for (int y = 0; y < gh; ++y) {
            for (int x = 0; x < gw; ++x) {
                float acc = 0.0f;
                for (int dy = -1; dy <= 1; ++dy) {
                    int yy = clampi(y + dy, 0, gh - 1);
                    for (int dx = -1; dx <= 1; ++dx) {
                        int xx = clampi(x + dx, 0, gw - 1);
                        acc += k[dy + 1] * k[dx + 1] * med[yy * gw + xx];
                    }
                }
                sm[y * gw + x] = acc;
            }
        }
        g.swap(sm);
    };
    smooth_grid(vx1, G1W, G1H);
    smooth_grid(vy1, G1W, G1H);

    // Level 2: 64x48 grid on 512x384 (step 8, patch radius 12 -> 25x25 strided by 2)
    constexpr int G2W = 64, G2H = 48;
    constexpr int W5 = 512, H5 = 384;
    flow_x.resize(G2W * G2H);
    flow_y.resize(G2W * G2H);

    for (int gy = 0; gy < G2H; ++gy) {
        int cy = gy * 8 + 4;
        float fy1 = (gy + 0.5f) * 0.5f - 0.5f;
        for (int gx = 0; gx < G2W; ++gx) {
            int cx = gx * 8 + 4;
            float fx1 = (gx + 0.5f) * 0.5f - 0.5f;
            float pvx = 2.0f * bilerp_grid(vx1.data(), G1W, G1H, fx1, fy1);
            float pvy = 2.0f * bilerp_grid(vy1.data(), G1W, G1H, fx1, fy1);
            int id0 = int(std::round(pvx));
            int jd0 = int(std::round(pvy));

            auto eval_p512 = [&](int dx, int dy) -> float {
                float sad = 0.0f;
                int cnt = 0;
                for (int py = -12; py <= 12; py += 2) {
                    int uy = cy + py, vy = uy + dy;
                    if (uy < 0 || uy >= H5 || vy < 0 || vy >= H5) continue;
                    for (int px = -12; px <= 12; px += 2) {
                        int ux = cx + px, vx = ux + dx;
                        if (ux < 0 || ux >= W5 || vx < 0 || vx >= W5) continue;
                        if (mask_u[clampi((ux * W_H) / W5, 0, W_H - 1)] || mask_v[clampi((vx * W_H) / W5, 0, W_H - 1)]) continue;
                        sad += std::fabs(u512[uy * W5 + ux] - v512[vy * W5 + vx]);
                        cnt++;
                    }
                }
                if (cnt < 20) return 1e20f;
                float reg = 4.0f * ((dx - pvx) * (dx - pvx) + (dy - pvy) * (dy - pvy));
                return sad / cnt + reg;
            };

            float costs[5][5];
            float best_c = 1e30f;
            int bi = 2, bj = 2;
            for (int j = -2; j <= 2; ++j) {
                for (int i = -2; i <= 2; ++i) {
                    float c = eval_p512(id0 + i, jd0 + j);
                    costs[j + 2][i + 2] = c;
                    if (c < best_c) {
                        best_c = c;
                        bi = i + 2;
                        bj = j + 2;
                    }
                }
            }
            float subx = 0.0f, suby = 0.0f;
            if (bi > 0 && bi < 4) {
                float cl = costs[bj][bi - 1], cr = costs[bj][bi + 1];
                float den = 2.0f * (cl - 2.0f * best_c + cr);
                if (den > 1e-4f) subx = clampf((cl - cr) / den, -0.5f, 0.5f);
            }
            if (bj > 0 && bj < 4) {
                float cu = costs[bj - 1][bi], cd = costs[bj + 1][bi];
                float den = 2.0f * (cu - 2.0f * best_c + cd);
                if (den > 1e-4f) suby = clampf((cu - cd) / den, -0.5f, 0.5f);
            }
            // Convert 512x384 flow to W_H x H_H coordinates
            flow_x[gy * G2W + gx] = (float(W_H) / float(W5)) * (float(id0 + bi - 2) + subx);
            flow_y[gy * G2W + gx] = (float(H_H) / float(H5)) * (float(jd0 + bj - 2) + suby);
        }
    }
    smooth_grid(flow_x, G2W, G2H);
    smooth_grid(flow_y, G2W, G2H);
}

void downsample_H_to_512_smooth(const float* srcH, float* dst512) {
    std::vector<float> bin(N_512);
    area_downsample_f(srcH, W_H, H_H, bin.data(), W_512, H_512);
    gaussian_blur_sep(bin.data(), dst512, W_512, H_512, 1.5f);
}

struct ShotInfo {
    int id = 0;
    int u_start = 0;
    int u_end = 0; // inclusive
    float start_sec = 0.0f;
    float end_sec = 0.0f;
    float median_r_S0 = 0.0f;
    float median_r_G = 0.0f;
    float median_r_C2 = 0.0f;
    float r_clip_frac = 0.0f;
    float mean_meff = 1.0f;
    float beta_C2 = 0.0f;
    float chroma_gain = 0.0f;
    float rad_sigP[64];
    float rad_noiP[64];
};

struct GrainProfile {
    std::string name = "smooth";
    int temp_rad = 6;              // +-K unique frames
    float temp_tau = 5.0f;         // exp(-|dt|/tau)
    float occl_floor = 2.2f;       // * sig_L_sq
    float occl_scale = 2.5f;       // * sig_L_sq
    bool use_empirical_wiener = true;
    float flat_k_start = 260.0f;   // cutoff start if non-empirical or ceiling
    float flat_k_span = 80.0f;     // cosine rolloff span
    float boost_amp = 0.48f;
    float boost_k_max = 200.0f;
    int guided_rad = 2;            // 0 = disabled (preserves organic grain & crisp edges)
    bool use_local_contrast = true;
};

GrainProfile get_profile(const std::string& name) {
    GrainProfile p;
    p.name = name;
    if (name == "smooth") {
        // v1 baseline (identical to initial master)
        return p;
    } else if (name == "balanced_grain") {
        // v2: tight +-3 MC fusion, flat passband to 140 cyc/frame, smooth rolloff 140..290, no guided blur
        p.temp_rad = 3;
        p.temp_tau = 3.2f;
        p.occl_floor = 1.6f;
        p.occl_scale = 1.8f;
        p.use_empirical_wiener = false;
        p.flat_k_start = 135.0f;
        p.flat_k_span = 155.0f;
        p.boost_amp = 0.35f;
        p.boost_k_max = 160.0f;
        p.guided_rad = 0;
    } else if (name == "sharp_grain") {
        // v3: pure +-3 MC temporal fusion, ZERO spatial low-pass blur (keeps organic fine grain & optical micro-edges)
        p.temp_rad = 3;
        p.temp_tau = 3.2f;
        p.occl_floor = 1.6f;
        p.occl_scale = 1.8f;
        p.use_empirical_wiener = false;
        p.flat_k_start = 280.0f;
        p.flat_k_span = 110.0f;
        p.boost_amp = 0.22f;
        p.boost_k_max = 180.0f;
        p.guided_rad = 0;
    } else if (name == "raw_3f_grain") {
        // v4: minimal +-1 (3-frame) MC fusion, ZERO spatial blur, maximum authentic 8mm film grain
        p.temp_rad = 1;
        p.temp_tau = 2.0f;
        p.occl_floor = 1.5f;
        p.occl_scale = 1.6f;
        p.use_empirical_wiener = false;
        p.flat_k_start = 320.0f;
        p.flat_k_span = 100.0f;
        p.boost_amp = 0.15f;
        p.boost_k_max = 180.0f;
        p.guided_rad = 0;
    }
    return p;
}

int run_restore(const std::string& color_mov, const std::string& calib_path,
                const std::string& out_dir, bool verify_only,
                const GrainProfile& prof = GrainProfile{},
                double clip_start_sec = -1.0, double clip_dur_sec = -1.0,
                const std::string& out_prefix = "") {
    FFTW fftw;
    if (!fftw.init()) return 1;

    CalibData cal{};
    if (!load_calib(calib_path, cal)) {
        std::fprintf(stderr, "ERROR: cannot load %s\n", calib_path.c_str());
        return 1;
    }

    const bool is_clip = (clip_dur_sec > 0.0);

    // Precompute smooth bilinearly interpolated W_G, W_B and anti-aliasing mask at 2048x1536 FFT grid
    std::vector<float> lut_wG(CN_FULL), lut_wB(CN_FULL), lut_aa(CN_FULL);
    for (int y = 0; y < H_FULL; ++y) {
        int ky = (y <= H_FULL / 2) ? y : (H_FULL - y);
        float fy = (float(ky) * float(FBINS - 1)) / float(H_FULL / 2);
        float ny = float(ky) / float(H_FULL / 2);
        for (int x = 0; x < CW_FULL; ++x) {
            float fx = (float(x) * float(FBINS - 1)) / float(CW_FULL - 1);
            float nx = float(x) / float(W_FULL / 2);
            int idx = y * CW_FULL + x;
            if (x == 0 && y == 0) {
                lut_wG[idx] = cal.wG_mid;
                lut_wB[idx] = cal.wB_mid;
                lut_aa[idx] = 1.0f;
            } else {
                lut_wG[idx] = bilerp_grid(cal.wG, FBINS, FBINS, fx, fy);
                lut_wB[idx] = bilerp_grid(cal.wB, FBINS, FBINS, fx, fy);
                float rm = std::max(nx, ny);
                float aa = 1.0f;
                if (rm > 0.44f) {
                    float t = clampf((rm - 0.44f) / 0.06f, 0.0f, 1.0f);
                    aa = 0.5f * (1.0f + std::cos(3.14159265f * t));
                }
                lut_aa[idx] = aa;
            }
        }
    }

    // Phase B: Single-pass sequential decode + deduplicate + batch-parallel 2D-FFT cancel & cleaning
    std::printf("[Phase B] Streaming ProRes color scan (profile=%s%s) and deduplicating 25fps -> ~18fps...\n",
                prof.name.c_str(), is_clip ? ", clip" : ", full");
    std::fflush(stdout);

    std::string cmd;
    if (is_clip) {
        char ss_buf[64], t_buf[64];
        std::snprintf(ss_buf, sizeof(ss_buf), "%.3f", std::max(0.0, clip_start_sec));
        std::snprintf(t_buf, sizeof(t_buf), "%.3f", clip_dur_sec);
        cmd = "ffmpeg -hide_banner -loglevel error -ss " + std::string(ss_buf) +
              " -t " + std::string(t_buf) + " -i \"" + color_mov +
              "\" -f rawvideo -pix_fmt rgb48le -";
    } else {
        cmd = "ffmpeg -hide_banner -loglevel error -i \"" + color_mov +
              "\" -f rawvideo -pix_fmt rgb48le -";
    }
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) {
        std::fprintf(stderr, "ERROR: popen ffmpeg failed\n");
        return 1;
    }

    std::vector<int> orig_frame_idx;
    std::vector<int> repeat_count;
    std::vector<float> frame_mean;
    std::vector<float> frame_r_clip;
    std::vector<std::vector<int16_t>> cleaned_frames; // each N_H
    std::vector<std::vector<uint8_t>> scratch_masks;  // each W_H
    std::vector<std::vector<float>> coarse64;         // each N_64 (with frame_mean added for flat-field!)
    std::vector<std::vector<float>> coarseG64;        // each N_64
    std::vector<std::vector<float>> c2_128;           // each N_128
    std::vector<std::vector<float>> s_128;            // each N_128

    orig_frame_idx.reserve(4000);
    repeat_count.reserve(4000);
    frame_mean.reserve(4000);
    frame_r_clip.reserve(4000);
    cleaned_frames.reserve(4000);
    scratch_masks.reserve(4000);
    coarse64.reserve(4000);
    coarseG64.reserve(4000);
    c2_128.reserve(4000);
    s_128.reserve(4000);

    constexpr int BATCH = 20;
    std::vector<std::vector<uint16_t>> batch_raw(BATCH, std::vector<uint16_t>(N_FULL * 3));
    std::vector<uint16_t> prev_raw(N_FULL * 3);
    std::vector<uint16_t> cur_raw(N_FULL * 3);
    bool have_prev = false;
    int total_in_frames = 0;
    int batch_fill = 0;

    auto process_batch = [&](int count) {
        int base_u = int(cleaned_frames.size());
        cleaned_frames.resize(base_u + count);
        scratch_masks.resize(base_u + count);
        coarse64.resize(base_u + count);
        coarseG64.resize(base_u + count);
        c2_128.resize(base_u + count);
        s_128.resize(base_u + count);
        frame_mean.resize(base_u + count);
        frame_r_clip.resize(base_u + count);

        #pragma omp parallel for schedule(static)
        for (int b = 0; b < count; ++b) {
            int u = base_u + b;
            const uint16_t* rgb = batch_raw[b].data();
            std::vector<float> R(N_FULL), G(N_FULL), B(N_FULL);
            int r_clipped = 0;
            for (int k = 0; k < N_FULL; ++k) {
                uint16_t rv = rgb[3 * k];
                if (rv <= 256 || rv >= 65279) r_clipped++;
                R[k] = float(rv);
                G[k] = float(rgb[3 * k + 1]);
                B[k] = float(rgb[3 * k + 2]);
            }
            frame_r_clip[u] = float(r_clipped) / float(N_FULL);

            std::vector<cpx> fR(CN_FULL), fG(CN_FULL), fB(CN_FULL);
            fftw.exec_r2c(fftw.p_r2c_full, R.data(), fR.data());
            fftw.exec_r2c(fftw.p_r2c_full, G.data(), fG.data());
            fftw.exec_r2c(fftw.p_r2c_full, B.data(), fB.data());

            for (int idx = 0; idx < CN_FULL; ++idx) {
                float wg = lut_wG[idx], wb = lut_wB[idx], aa = lut_aa[idx];
                fR[idx].r = (fR[idx].r - wg * fG[idx].r - wb * fB[idx].r) * aa;
                fR[idx].i = (fR[idx].i - wg * fG[idx].i - wb * fB[idx].i) * aa;
            }
            // Re-use R buffer for inverse FFT
            fftw.exec_c2r(fftw.p_c2r_full, fR.data(), R.data());
            const float invN = 1.0f / float(N_FULL);

            // 2x2 area bin to W_H x H_H for S and G
            std::vector<float> S_h(N_H), G_h(N_H);
            for (int y = 0; y < H_H; ++y) {
                const float* sr0 = R.data() + (2 * y) * W_FULL;
                const float* sr1 = R.data() + (2 * y + 1) * W_FULL;
                const float* gr0 = G.data() + (2 * y) * W_FULL;
                const float* gr1 = G.data() + (2 * y + 1) * W_FULL;
                for (int x = 0; x < W_H; ++x) {
                    S_h[y * W_H + x] = 0.25f * invN * (sr0[2 * x] + sr0[2 * x + 1] + sr1[2 * x] + sr1[2 * x + 1]);
                    G_h[y * W_H + x] = 0.25f * (gr0[2 * x] + gr0[2 * x + 1] + gr1[2 * x] + gr1[2 * x + 1]);
                }
            }

            // Coarse 128x96 area bin for C2 = G - alpha_GB * B
            std::vector<float> c2(N_128, 0.0f);
            for (int y = 0; y < H_128; ++y) {
                int y0 = (y * H_FULL) / H_128;
                int y1 = std::max(y0 + 1, ((y + 1) * H_FULL) / H_128);
                for (int x = 0; x < W_128; ++x) {
                    int x0 = (x * W_FULL) / W_128;
                    int x1 = std::max(x0 + 1, ((x + 1) * W_FULL) / W_128);
                    double sum = 0.0;
                    int cnt = 0;
                    for (int yy = y0; yy < y1; ++yy) {
                        for (int xx = x0; xx < x1; ++xx) {
                            int idx = yy * W_FULL + xx;
                            sum += double(G[idx]) - double(cal.alpha_GB) * double(B[idx]);
                            cnt++;
                        }
                    }
                    c2[y * W_128 + x] = float(sum / std::max(1, cnt));
                }
            }
            c2_128[u].swap(c2);

            // Despike pinholes & clean vertical scratches at W_H x H_H
            despike_pinholes(S_h.data(), G_h.data(), W_H, H_H);
            std::vector<uint8_t> smask;
            clean_vertical_scratches(S_h.data(), G_h.data(), W_H, H_H, smask);
            scratch_masks[u].swap(smask);

            // Compute unmasked interior spatial mean
            double msum = 0.0;
            int mcnt = 0;
            int my0 = int(0.03f * H_H), my1 = H_H - my0;
            int mx0 = int(0.03f * W_H), mx1 = W_H - mx0;
            for (int y = my0; y < my1; ++y) {
                for (int x = mx0; x < mx1; ++x) {
                    if (!scratch_masks[u][x]) {
                        msum += S_h[y * W_H + x];
                        mcnt++;
                    }
                }
            }
            float fmean = float(msum / std::max(1, mcnt));
            frame_mean[u] = fmean;

            // Store zero-mean int16_t scaled by 4.0f
            std::vector<int16_t> q(N_H);
            for (int i = 0; i < N_H; ++i) {
                float v = (S_h[i] - fmean) * SCALE_I16;
                q[i] = int16_t(clampf(std::round(v), -32767.0f, 32767.0f));
            }
            cleaned_frames[u].swap(q);

            // Store 128x96 S_h (zero-mean) and 64x48 S_h (with frame_mean!) + 64x48 G_h
            std::vector<float> sh128(N_128, 0.0f);
            area_downsample_f(S_h.data(), W_H, H_H, sh128.data(), W_128, H_128);
            for (float& v : sh128) v -= fmean;
            s_128[u].swap(sh128);

            std::vector<float> c64(N_64, 0.0f), g64(N_64, 0.0f);
            area_downsample_f(S_h.data(), W_H, H_H, c64.data(), W_64, H_64);
            area_downsample_f(G_h.data(), W_H, H_H, g64.data(), W_64, H_64);
            coarse64[u].swap(c64);
            coarseG64[u].swap(g64);
        }
    };

    while (std::fread(cur_raw.data(), 2, N_FULL * 3, pipe) == size_t(N_FULL * 3)) {
        if (have_prev) {
            double mae = 0.0;
            int cnt = 0;
            for (int k = 0; k < N_FULL * 3; k += 97) {
                mae += std::abs(int(cur_raw[k]) - int(prev_raw[k]));
                cnt++;
            }
            mae /= cnt;
            if (mae < 25.0) {
                repeat_count.back()++;
                total_in_frames++;
                continue;
            }
        }
        orig_frame_idx.push_back(total_in_frames);
        repeat_count.push_back(1);
        batch_raw[batch_fill] = cur_raw;
        prev_raw.swap(cur_raw);
        have_prev = true;
        batch_fill++;
        total_in_frames++;

        if (batch_fill == BATCH) {
            process_batch(batch_fill);
            batch_fill = 0;
            if (cleaned_frames.size() % 400 == 0) {
                std::printf("  decoded %d raw frames -> %zu unique frames...\n",
                            total_in_frames, cleaned_frames.size());
                std::fflush(stdout);
            }
        }
    }
    if (batch_fill > 0) process_batch(batch_fill);
    pclose(pipe);

    const int U = int(cleaned_frames.size());
    if (U == 0) {
        std::fprintf(stderr, "ERROR: no frames decoded from input video.\n");
        return 1;
    }
    const double total_duration_sec = double(total_in_frames) / IN_FPS;
    const double native_fps = double(U) / std::max(1e-6, total_duration_sec);
    std::printf("[Phase B] Done: %d raw %.3ffps frames -> %d unique physical frames (native fps = %.4f, duration = %.2fs)\n",
                total_in_frames, IN_FPS, U, native_fps, total_duration_sec);
    std::fflush(stdout);

    // Phase C: 15-second Rolling Base-Fog Flat-Field, Scene-Cut Detection, Per-Shot Analysis & Stabilization
    std::printf("[Phase C] Computing 15s rolling flat-field, scene cuts, stabilization, and empirical Wiener MTFs...\n");
    std::fflush(stdout);

    std::vector<std::vector<float>> flat64(U, std::vector<float>(N_64, 0.0f));
    #pragma omp parallel for schedule(dynamic, 16)
    for (int u = 0; u < U; ++u) {
        int u0 = std::max(0, u - 135);
        int u1 = std::min(U - 1, u + 135);
        int win_len = u1 - u0 + 1;
        std::vector<float> vals(win_len);
        std::vector<float> raw_ff(N_64);
        for (int p = 0; p < N_64; ++p) {
            for (int k = 0; k < win_len; ++k) vals[k] = coarse64[u0 + k][p];
            // 25%..75% interquartile mean (fast & robust to outlier frames/shots)
            int q1 = win_len / 4;
            int q3 = (3 * win_len) / 4;
            std::nth_element(vals.begin(), vals.begin() + q1, vals.end());
            std::nth_element(vals.begin() + q1, vals.begin() + q3, vals.end());
            double acc = 0.0;
            for (int k = q1; k <= q3; ++k) acc += vals[k];
            raw_ff[p] = float(acc / std::max(1, q3 - q1 + 1));
        }
        // Center flat-field relative to frame's own mean so subtracting flat_field - frame_mean removes spatial shading!
        // Use wider spatial blur on short clips so static foreground subjects inside a single shot are never subtracted
        gaussian_blur_sep(raw_ff.data(), flat64[u].data(), W_64, H_64, is_clip ? 5.0f : 2.0f);
    }

    // Flat-fielded smoothed 64x48 frames for scene-cut detection
    std::vector<std::vector<float>> ff_s64(U, std::vector<float>(N_64));
    std::vector<std::vector<float>> sm_g64(U, std::vector<float>(N_64));
    #pragma omp parallel for schedule(static)
    for (int u = 0; u < U; ++u) {
        std::vector<float> tmp(N_64);
        for (int p = 0; p < N_64; ++p) tmp[p] = coarse64[u][p] - flat64[u][p];
        gaussian_blur_sep(tmp.data(), ff_s64[u].data(), W_64, H_64, 1.2f);
        gaussian_blur_sep(coarseG64[u].data(), sm_g64[u].data(), W_64, H_64, 1.2f);
    }

    std::vector<float> r_max(U, 0.0f), r_G_pair(U, 0.0f);
    std::vector<int> shift64_x(U, 0), shift64_y(U, 0);
    #pragma omp parallel for schedule(static)
    for (int u = 0; u < U - 1; ++u) {
        int bdx = 0, bdy = 0;
        float br = 0.0f;
        best_shift_64(ff_s64[u].data(), ff_s64[u + 1].data(), 2, bdx, bdy, br);
        r_max[u] = br;
        shift64_x[u] = bdx;
        shift64_y[u] = bdy;

        // Also measure G correlation at same alignment (for Re-plan check!)
        int gx = 0, gy = 0;
        float gr = 0.0f;
        best_shift_64(sm_g64[u].data(), sm_g64[u + 1].data(), 2, gx, gy, gr);
        r_G_pair[u] = gr;
    }

    // Scene cut detection (strict on sharp correlation drops to never merge indoor & outdoor shots!)
    std::vector<int> shot_id(U, 0);
    std::vector<int> cut_points;
    cut_points.push_back(0);
    int cur_shot = 0;
    int last_cut = 0;
    for (int u = 0; u < U - 1; ++u) {
        shot_id[u] = cur_shot;
        std::vector<float> loc;
        for (int k = std::max(0, u - 5); k <= std::min(U - 2, u + 5); ++k) {
            if (k != u) loc.push_back(r_max[k]);
        }
        std::nth_element(loc.begin(), loc.begin() + loc.size() / 2, loc.end());
        float lmed = loc[loc.size() / 2];

        bool is_cut = (r_max[u] < 0.30f && r_max[u] < 0.55f * lmed) || (r_max[u] < 0.14f);
        if (is_cut && (u - last_cut >= 8 || r_max[u] < 0.03f)) {
            cur_shot++;
            last_cut = u + 1;
            cut_points.push_back(u + 1);
        }
    }
    shot_id[U - 1] = cur_shot;
    const int num_shots = cur_shot + 1;
    std::printf("[Phase C] Detected %d distinct camera shots across %.1fs reel.\n", num_shots, total_duration_sec);

    // Precompute flat-fielded 256x192 Gaussian-bandpassed frames for global stabilization & pyramid Level-1 flow
    std::vector<std::vector<float>> pyr256(U, std::vector<float>(N_256));
    #pragma omp parallel for schedule(dynamic, 16)
    for (int u = 0; u < U; ++u) {
        std::vector<float> tmp(N_256);
        const int16_t* q = cleaned_frames[u].data();
        const float fm = frame_mean[u];
        const float* ff = flat64[u].data();
        for (int y = 0; y < H_256; ++y) {
            int y0 = (y * H_H) / H_256;
            int y1 = std::max(y0 + 1, ((y + 1) * H_H) / H_256);
            float fy = (y + 0.5f) * (float(H_64) / float(H_256)) - 0.5f;
            for (int x = 0; x < W_256; ++x) {
                int x0 = (x * W_H) / W_256;
                int x1 = std::max(x0 + 1, ((x + 1) * W_H) / W_256);
                float fx = (x + 0.5f) * (float(W_64) / float(W_256)) - 0.5f;
                float sum = 0.0f;
                int cnt = 0;
                for (int yy = y0; yy < y1; ++yy) {
                    const int16_t* row = q + yy * W_H;
                    for (int xx = x0; xx < x1; ++xx) {
                        sum += row[xx];
                        cnt++;
                    }
                }
                float val = (sum * (INV_SCALE_I16 / std::max(1, cnt))) + fm - bilerp_grid(ff, W_64, H_64, fx, fy);
                tmp[y * W_256 + x] = val;
            }
        }
        gaussian_blur_sep(tmp.data(), pyr256[u].data(), W_256, H_256, 1.5f);
    }

    // Sub-pixel global shift per frame (at W_H x H_H coordinates) & intra-shot stabilization
    std::vector<float> step_dx(U, 0.0f), step_dy(U, 0.0f);
    #pragma omp parallel for schedule(dynamic, 16)
    for (int u = 1; u < U; ++u) {
        if (shot_id[u] != shot_id[u - 1]) continue;
        float dx256 = 0.0f, dy256 = 0.0f;
        estimate_global_shift_256(pyr256[u - 1].data(), pyr256[u].data(),
                                  scratch_masks[u - 1].data(), scratch_masks[u].data(),
                                  shift64_x[u - 1] * 4, shift64_y[u - 1] * 4, dx256, dy256);
        step_dx[u] = dx256 * (float(W_H) / float(W_256));
        step_dy[u] = dy256 * (float(H_H) / float(H_256));
    }

    std::vector<float> cum_x(U, 0.0f), cum_y(U, 0.0f);
    std::vector<float> stab_dx(U, 0.0f), stab_dy(U, 0.0f);
    std::vector<ShotInfo> shots(num_shots);

    for (int s = 0; s < num_shots; ++s) {
        int u0 = cut_points[s];
        int u1 = (s + 1 < num_shots) ? (cut_points[s + 1] - 1) : (U - 1);
        shots[s].id = s;
        shots[s].u_start = u0;
        shots[s].u_end = u1;
        shots[s].start_sec = float(double(orig_frame_idx[u0]) / IN_FPS);
        shots[s].end_sec = float(double(orig_frame_idx[u1] + repeat_count[u1]) / IN_FPS);

        cum_x[u0] = 0.0f;
        cum_y[u0] = 0.0f;
        for (int u = u0 + 1; u <= u1; ++u) {
            cum_x[u] = cum_x[u - 1] + step_dx[u];
            cum_y[u] = cum_y[u - 1] + step_dy[u];
        }
        // Gaussian smooth trajectory (sigma_t = 10 frames) to preserve intentional pans while removing shake
        for (int u = u0; u <= u1; ++u) {
            double sx = 0, sy = 0, sw = 0;
            for (int k = std::max(u0, u - 30); k <= std::min(u1, u + 30); ++k) {
                double w = std::exp(-0.5 * double((k - u) * (k - u)) / 100.0);
                sx += w * cum_x[k];
                sy += w * cum_y[k];
                sw += w;
            }
            float target_x = float(sx / sw);
            float target_y = float(sy / sw);
            float max_stab_x = 0.028f * float(W_H);
            float max_stab_y = 0.028f * float(H_H);
            stab_dx[u] = clampf(target_x - cum_x[u], -max_stab_x, max_stab_x);
            stab_dy[u] = clampf(target_y - cum_y[u], -max_stab_y, max_stab_y);
        }

        // Shot stats & Re-plan checks
        std::vector<float> rs, rg;
        double clip_sum = 0.0;
        for (int u = u0; u <= u1; ++u) {
            clip_sum += frame_r_clip[u];
            if (u < u1) {
                rs.push_back(r_max[u]);
                rg.push_back(r_G_pair[u]);
            }
        }
        shots[s].r_clip_frac = float(clip_sum / std::max(1, u1 - u0 + 1));
        if (!rs.empty()) {
            std::nth_element(rs.begin(), rs.begin() + rs.size() / 2, rs.end());
            std::nth_element(rg.begin(), rg.begin() + rg.size() / 2, rg.end());
            shots[s].median_r_S0 = rs[rs.size() / 2];
            shots[s].median_r_G = rg[rg.size() / 2];
        }
        if (shots[s].r_clip_frac > 0.05f || (shots[s].median_r_S0 < 0.0f && shots[s].median_r_G > 0.30f)) {
            std::printf("WARNING [REPLAN CHECK]: Shot %02d (%.1fs-%.1fs) clip=%.3f r_S0=%.3f r_G=%.3f\n",
                        s, shots[s].start_sec, shots[s].end_sec,
                        shots[s].r_clip_frac, shots[s].median_r_S0, shots[s].median_r_G);
        }
    }

    // Measure Global Prior + Per-Shot Radially Isotropic Empirical 2D Signal/Noise Power Spectrum
    // (Excluding kx==0 / ky==0 periodic-boundary axes and Hann-windowing edges eliminates all FFT cross-hatch striping!)
    constexpr int RBINS = 64;
    std::vector<double> glob_sigP(RBINS, 0.0), glob_noiP(RBINS, 1e-3);
    int glob_pairs = 0;

    auto get_flat_1024 = [&](int u, std::vector<float>& dst) {
        dst.resize(N_H);
        const int16_t* q = cleaned_frames[u].data();
        const float fm = frame_mean[u];
        const float* ff = flat64[u].data();
        for (int y = 0; y < H_H; ++y) {
            float fy = (y + 0.5f) * (float(H_64) / float(H_H)) - 0.5f;
            for (int x = 0; x < W_H; ++x) {
                float fx = (x + 0.5f) * (float(W_64) / float(W_H)) - 0.5f;
                dst[y * W_H + x] = q[y * W_H + x] * INV_SCALE_I16 + fm - bilerp_grid(ff, W_64, H_64, fx, fy);
            }
        }
    };

    // Precompute smooth Tukey window (10% edge taper) ONLY for unbiased power-spectrum estimation
    std::vector<float> win_x(W_H, 1.0f), win_y(H_H, 1.0f);
    for (int x = 0; x < 64; ++x) {
        float w = 0.5f * (1.0f - std::cos(3.14159265f * float(x) / 64.0f));
        win_x[x] = w;
        win_x[W_H - 1 - x] = w;
    }
    for (int y = 0; y < 48; ++y) {
        float w = 0.5f * (1.0f - std::cos(3.14159265f * float(y) / 48.0f));
        win_y[y] = w;
        win_y[H_H - 1 - y] = w;
    }

    // Per-shot isotropic radial Wiener power spectra (in parallel across shots!)
    std::vector<std::vector<double>> shot_sig_acc(num_shots, std::vector<double>(RBINS, 0.0));
    std::vector<std::vector<double>> shot_noi_acc(num_shots, std::vector<double>(RBINS, 0.0));
    std::vector<int> shot_pair_cnt(num_shots, 0);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < num_shots; ++s) {
        int u0 = shots[s].u_start, u1 = shots[s].u_end;
        int len = u1 - u0;
        if (len < 1) continue;
        int stride = std::max(1, len / 10);
        std::vector<float> f0(N_H), f1(N_H), f1_shift(N_H);
        std::vector<cpx> c0(CN_H), c1(CN_H);

        for (int u = u0; u < u1; u += stride) {
            get_flat_1024(u, f0);
            get_flat_1024(u + 1, f1);
            float dx = step_dx[u + 1], dy = step_dy[u + 1];
            for (int y = 0; y < H_H; ++y) {
                float wy = win_y[y];
                for (int x = 0; x < W_H; ++x) {
                    float w = wy * win_x[x];
                    f1_shift[y * W_H + x] = sample_bilinear(f1.data(), W_H, H_H, x + dx, y + dy) * w;
                    f0[y * W_H + x] *= w;
                }
            }
            fftw.exec_r2c(fftw.p_r2c_half, f0.data(), c0.data());
            fftw.exec_r2c(fftw.p_r2c_half, f1_shift.data(), c1.data());

            for (int y = 0; y < H_H; ++y) {
                int ky = (y <= H_H / 2) ? y : (H_H - y);
                if (ky == 0) continue; // exclude periodic boundary axis
                for (int x = 1; x < CW_H; ++x) {
                    float k_mag = std::hypot(float(x), float(ky) * (float(W_H) / float(H_H)));
                    int rb = std::min(RBINS - 1, int(k_mag * float(RBINS) / float(W_H / 2)));
                    int idx = y * CW_H + x;
                    double mult = (x == W_H / 2) ? 1.0 : 2.0;
                    double sp = double(c0[idx].r) * c1[idx].r + double(c0[idx].i) * c1[idx].i;
                    double dr = double(c0[idx].r) - c1[idx].r;
                    double di = double(c0[idx].i) - c1[idx].i;
                    double np = 0.5 * (dr * dr + di * di);
                    shot_sig_acc[s][rb] += mult * sp;
                    shot_noi_acc[s][rb] += mult * np;
                }
            }
            shot_pair_cnt[s]++;
        }
    }

    for (int s = 0; s < num_shots; ++s) {
        if (shot_pair_cnt[s] == 0) continue;
        for (int b = 0; b < RBINS; ++b) {
            glob_sigP[b] += std::max(0.0, shot_sig_acc[s][b]) / shot_pair_cnt[s];
            glob_noiP[b] += shot_noi_acc[s][b] / shot_pair_cnt[s];
        }
        glob_pairs++;
    }
    for (int b = 0; b < RBINS; ++b) {
        glob_sigP[b] /= std::max(1, glob_pairs);
        glob_noiP[b] /= std::max(1, glob_pairs);
    }
    for (int s = 0; s < num_shots; ++s) {
        for (int b = 0; b < RBINS; ++b) {
            double sp = shot_pair_cnt[s] > 0 ? std::max(0.0, shot_sig_acc[s][b] / shot_pair_cnt[s]) : glob_sigP[b];
            double np = shot_pair_cnt[s] > 0 ? (shot_noi_acc[s][b] / shot_pair_cnt[s]) : glob_noiP[b];
            shots[s].rad_sigP[b] = float(0.80 * sp + 0.20 * glob_sigP[b]);
            shots[s].rad_noiP[b] = float(std::max(1.0, 0.80 * np + 0.20 * glob_noiP[b]));
        }
    }

    // Orthogonal 2nd Chroma Channel C2 projection & temporal SNR gating per shot (on 128x96)
    std::vector<std::vector<float>> c2_orth(U, std::vector<float>(N_128, 0.0f));
    #pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < num_shots; ++s) {
        int u0 = shots[s].u_start, u1 = shots[s].u_end;
        // Regress C2 on S1 within shot to project out luminance
        double sum_sc = 0, sum_ss = 1e-6;
        for (int u = u0; u <= u1; ++u) {
            double mc = 0;
            for (int i = 0; i < N_128; ++i) mc += c2_128[u][i];
            mc /= N_128;
            for (int i = 0; i < N_128; ++i) {
                double cs = c2_128[u][i] - mc;
                double ss = s_128[u][i];
                sum_sc += cs * ss;
                sum_ss += ss * ss;
            }
        }
        float beta = float(sum_sc / sum_ss);
        shots[s].beta_C2 = beta;

        std::vector<std::vector<float>> tmp_c2(u1 - u0 + 1, std::vector<float>(N_128));
        for (int u = u0; u <= u1; ++u) {
            double mc = 0;
            for (int i = 0; i < N_128; ++i) mc += c2_128[u][i];
            mc /= N_128;
            for (int i = 0; i < N_128; ++i) {
                tmp_c2[u - u0][i] = float((c2_128[u][i] - mc) - beta * s_128[u][i]);
            }
        }
        // Compute shot temporal correlation of orthogonal C2 at aligned pairs
        std::vector<float> corrs;
        for (int u = u0; u < u1; ++u) {
            float dx = step_dx[u + 1] * (float(W_128) / float(W_H));
            float dy = step_dy[u + 1] * (float(H_128) / float(H_H));
            double num = 0, d0 = 0, d1 = 0;
            for (int y = 8; y < H_128 - 8; ++y) {
                for (int x = 8; x < W_128 - 8; ++x) {
                    float a = tmp_c2[u - u0][y * W_128 + x];
                    float b = sample_bilinear(tmp_c2[u + 1 - u0].data(), W_128, H_128, x + dx, y + dy);
                    num += a * b;
                    d0 += a * a;
                    d1 += b * b;
                }
            }
            corrs.push_back(float(num / (std::sqrt(d0 * d1) + 1e-9)));
        }
        float r_c2 = 0.0f;
        if (!corrs.empty()) {
            std::nth_element(corrs.begin(), corrs.begin() + corrs.size() / 2, corrs.end());
            r_c2 = corrs[corrs.size() / 2];
        }
        shots[s].median_r_C2 = r_c2;
        shots[s].chroma_gain = clampf((r_c2 - 0.08f) / 0.20f, 0.0f, 1.0f);

        // Motion-aligned +-8 frame temporal average + Gaussian smooth (sigma=2.5 on 128x96)
        for (int u = u0; u <= u1; ++u) {
            std::vector<float> acc(N_128, 0.0f), wsum(N_128, 0.0f);
            for (int v = std::max(u0, u - 8); v <= std::min(u1, u + 8); ++v) {
                float w = std::exp(-std::fabs(float(v - u)) / 6.0f);
                float dx = (cum_x[v] - cum_x[u]) * (float(W_128) / float(W_H));
                float dy = (cum_y[v] - cum_y[u]) * (float(H_128) / float(H_H));
                for (int y = 0; y < H_128; ++y) {
                    for (int x = 0; x < W_128; ++x) {
                        acc[y * W_128 + x] += w * sample_bilinear(tmp_c2[v - u0].data(), W_128, H_128, x + dx, y + dy);
                        wsum[y * W_128 + x] += w;
                    }
                }
            }
            for (int i = 0; i < N_128; ++i) acc[i] /= std::max(1e-6f, wsum[i]);
            gaussian_blur_sep(acc.data(), c2_orth[u].data(), W_128, H_128, 2.5f);
        }
    }

    // Target timestamps for verification keyframes
    std::vector<float> verify_secs = {5.0f, 55.0f, 76.0f, 105.0f, 145.0f, 185.0f};
    std::vector<int> target_frames;
    if (verify_only) {
        for (float sec : verify_secs) {
            int best_u = 0;
            float best_d = 1e9f;
            for (int u = 0; u < U; ++u) {
                float d = std::fabs(float(double(orig_frame_idx[u]) / IN_FPS) - sec);
                if (d < best_d) {
                    best_d = d;
                    best_u = u;
                }
            }
            // Include +-15 neighborhood so shot-consistent percentile smoothing works identically to full run!
            int s = shot_id[best_u];
            for (int u = std::max(shots[s].u_start, best_u - 15);
                 u <= std::min(shots[s].u_end, best_u + 15); ++u) {
                target_frames.push_back(u);
            }
        }
        std::sort(target_frames.begin(), target_frames.end());
        target_frames.erase(std::unique(target_frames.begin(), target_frames.end()), target_frames.end());
    } else {
        target_frames.resize(U);
        std::iota(target_frames.begin(), target_frames.end(), 0);
    }

    // Phase D: Multi-Scale Motion-Compensated Temporal Fusion + Empirical 2D Spatial Wiener & Guided Polish
    std::printf("[Phase D] Running 20-thread motion-compensated temporal fusion & spatial Wiener on %zu frames...\n",
                target_frames.size());
    std::fflush(stdout);

    std::vector<std::vector<int16_t>> fused_frames(U);
    std::vector<float> frame_p01(U, 0.0f), frame_p50(U, 0.0f), frame_p99(U, 1.0f), frame_sig_post(U, 1.0f);
    std::vector<float> frame_meff(U, 1.0f);

    int done_cnt = 0;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int ti = 0; ti < int(target_frames.size()); ++ti) {
        int u = target_frames[ti];
        int s = shot_id[u];
        int v0 = std::max(shots[s].u_start, u - prof.temp_rad);
        int v1 = std::min(shots[s].u_end, u + prof.temp_rad);
        int n_nb = v1 - v0 + 1;

        std::vector<float> f_u(N_H), lp_u(N_H), u512(N_512);
        get_flat_1024(u, f_u);
        gaussian_blur_sep(f_u.data(), lp_u.data(), W_H, H_H, 6.0f);
        downsample_H_to_512_smooth(f_u.data(), u512.data());
        float sig_n = std::max(1.0f, estimate_noise_std_diff(f_u.data(), W_H, H_H));
        // Expected noise std after Gaussian sigma=6 low-pass
        float sig_L_sq = (sig_n * sig_n) / (4.0f * 3.14159265f * 18.0f);

        std::vector<std::vector<float>> warped(n_nb, std::vector<float>(N_H));
        std::vector<std::vector<float>> weights(n_nb, std::vector<float>(N_H, 0.0f));
        std::vector<float> f_v(N_H), v512(N_512), lp_v(N_H), flow_x, flow_y;

        // First warp all neighbors
        for (int ni = 0; ni < n_nb; ++ni) {
            int v = v0 + ni;
            if (v == u) {
                warped[ni] = f_u;
                std::fill(weights[ni].begin(), weights[ni].end(), 1.0f);
                continue;
            }
            get_flat_1024(v, f_v);
            downsample_H_to_512_smooth(f_v.data(), v512.data());
            float init_gx = cum_x[v] - cum_x[u];
            float init_gy = cum_y[v] - cum_y[u];
            compute_patch_flow(pyr256[u].data(), pyr256[v].data(),
                               u512.data(), v512.data(),
                               scratch_masks[u].data(), scratch_masks[v].data(),
                               init_gx, init_gy, flow_x, flow_y);

            const uint8_t* m_v = scratch_masks[v].data();
            float* wp = warped[ni].data();
            for (int y = 0; y < H_H; ++y) {
                float gy = (y + 0.5f) * (48.0f / float(H_H)) - 0.5f;
                for (int x = 0; x < W_H; ++x) {
                    float gx = (x + 0.5f) * (64.0f / float(W_H)) - 0.5f;
                    float dx = bilerp_grid(flow_x.data(), 64, 48, gx, gy);
                    float dy = bilerp_grid(flow_y.data(), 64, 48, gx, gy);
                    wp[y * W_H + x] = sample_bilinear(f_v.data(), W_H, H_H, x + dx, y + dy);
                }
            }

            // Compute low-pass structural discrepancy
            gaussian_blur_sep(wp, lp_v.data(), W_H, H_H, 6.0f);

            // Refine sig_L_sq from immediate neighbor (|v - u| == 1) MAD
            if (std::abs(v - u) == 1) {
                std::vector<float> ad;
                ad.reserve(N_H / 64);
                for (int i = 0; i < N_H; i += 64) ad.push_back(std::fabs(lp_v[i] - lp_u[i]));
                std::nth_element(ad.begin(), ad.begin() + ad.size() / 2, ad.end());
                float s_est = ad[ad.size() / 2] / (0.6745f * 1.41421356f);
                sig_L_sq = std::max(sig_L_sq, s_est * s_est);
            }

            float tw = std::exp(-std::fabs(float(v - u)) / prof.temp_tau);
            float* wt = weights[ni].data();
            for (int y = 0; y < H_H; ++y) {
                float gy = (y + 0.5f) * (48.0f / float(H_H)) - 0.5f;
                for (int x = 0; x < W_H; ++x) {
                    int idx = y * W_H + x;
                    float diff = lp_v[idx] - lp_u[idx];
                    float d2 = diff * diff;
                    float excess = std::max(0.0f, d2 - prof.occl_floor * sig_L_sq);
                    float w = tw * std::exp(-excess / (prof.occl_scale * sig_L_sq + 1e-6f));
                    // Downweight pixels coming from a scratch column in neighbor v
                    float gx = (x + 0.5f) * (64.0f / float(W_H)) - 0.5f;
                    int vx = clampi(int(std::round(x + bilerp_grid(flow_x.data(), 64, 48, gx, gy))), 0, W_H - 1);
                    if (m_v[vx]) w *= 0.15f;
                    wt[idx] = w;
                }
            }
        }

        // Winsorized Bilateral-Wiener Temporal Fusion
        std::vector<float> temp_fused(N_H);
        double meff_sum = 0.0;
        float vals_buf[16];
        for (int i = 0; i < N_H; ++i) {
            int valid_cnt = 0;
            for (int ni = 0; ni < n_nb; ++ni) {
                if (weights[ni][i] > 0.25f) vals_buf[valid_cnt++] = warped[ni][i];
            }
            float med_v = f_u[i];
            if (valid_cnt >= 3) {
                std::nth_element(vals_buf, vals_buf + valid_cnt / 2, vals_buf + valid_cnt);
                med_v = vals_buf[valid_cnt / 2];
            }
            float clamp_mult = (prof.temp_rad <= 3) ? 2.2f : 2.8f;
            float lo_c = med_v - clamp_mult * sig_n;
            float hi_c = med_v + clamp_mult * sig_n;

            float wsum = 0.0f, wsq = 0.0f, acc = 0.0f;
            for (int ni = 0; ni < n_nb; ++ni) {
                float w = weights[ni][i];
                float val = (valid_cnt >= 3) ? clampf(warped[ni][i], lo_c, hi_c) : warped[ni][i];
                acc += w * val;
                wsum += w;
                wsq += w * w;
            }
            temp_fused[i] = acc / std::max(1e-6f, wsum);
            meff_sum += double(wsum * wsum) / std::max(1e-6, double(wsq));
        }
        float meff = float(meff_sum / double(N_H));
        frame_meff[u] = meff;

        // Post-Temporal Radially Isotropic Spatial Filter (Empirical Wiener OR Flat-Passband Organic Grain Profile)
        float rad_Hw[RBINS];
        for (int b = 0; b < RBINS; ++b) {
            float sp = shots[s].rad_sigP[b];
            float np = shots[s].rad_noiP[b];
            rad_Hw[b] = sp / (sp + 0.65f * (np / std::max(1.0f, meff)) + 1e-6f);
        }
        rad_Hw[0] = 1.0f;
        for (int b = 1; b < RBINS; ++b) rad_Hw[b] = std::min(rad_Hw[b], rad_Hw[b - 1] * 0.99f + 0.01f);
        float sm_Hw[RBINS];
        for (int b = 0; b < RBINS; ++b) {
            float l = rad_Hw[std::max(0, b - 1)];
            float c = rad_Hw[b];
            float r = rad_Hw[std::min(RBINS - 1, b + 1)];
            sm_Hw[b] = 0.25f * l + 0.50f * c + 0.25f * r;
        }
        sm_Hw[0] = 1.0f;

        std::vector<cpx> c_buf(CN_H);
        fftw.exec_r2c(fftw.p_r2c_half, temp_fused.data(), c_buf.data());
        for (int y = 0; y < H_H; ++y) {
            int ky = (y <= H_H / 2) ? y : (H_H - y);
            for (int x = 0; x < CW_H; ++x) {
                int idx = y * CW_H + x;
                if (x == 0 && y == 0) continue;
                float k_mag = std::hypot(float(x), float(ky) * (float(W_H) / float(H_H)));
                float Hw = 1.0f;
                if (prof.use_empirical_wiener) {
                    float fr = clampf(k_mag * float(RBINS - 1) / float(W_H / 2), 0.0f, float(RBINS - 1));
                    int r0 = int(fr), r1 = std::min(r0 + 1, RBINS - 1);
                    float tr = fr - r0;
                    Hw = (1.0f - tr) * sm_Hw[r0] + tr * sm_Hw[r1];
                }
                if (k_mag > prof.flat_k_start) {
                    float t = clampf((k_mag - prof.flat_k_start) / prof.flat_k_span, 0.0f, 1.0f);
                    Hw *= 0.5f * (1.0f + std::cos(3.14159265f * t));
                }
                float boost = 1.0f;
                if (prof.boost_amp > 0.0f && k_mag <= prof.boost_k_max) {
                    boost = 1.0f + prof.boost_amp * Hw * Hw * std::sin(3.14159265f * (k_mag / prof.boost_k_max));
                }
                float gain = Hw * boost;
                c_buf[idx].r *= gain;
                c_buf[idx].i *= gain;
            }
        }
        fftw.exec_c2r(fftw.p_c2r_half, c_buf.data(), temp_fused.data());
        const float invNH = 1.0f / float(N_H);
        for (float& v : temp_fused) v *= invNH;

        // Edge-Preserving Guided Filter Polish (disabled when guided_rad == 0 for pure organic film grain!)
        float sig_post = std::max(1.0f, estimate_noise_std_diff(temp_fused.data(), W_H, H_H));
        frame_sig_post[u] = sig_post;
        std::vector<float> polished(N_H);
        if (prof.guided_rad > 0) {
            guided_filter_self(temp_fused.data(), polished.data(), W_H, H_H, prof.guided_rad,
                               (0.7f * sig_post) * (0.7f * sig_post));
        } else {
            polished.swap(temp_fused);
        }

        // Apply Stabilization Shift + 3.2% Border Crop Resample (eliminates dark sprocket burn & black borders)
        std::vector<float> stab_img(N_H);
        const float crop_x0 = 0.032f * float(W_H), crop_x1 = 0.968f * float(W_H);
        const float crop_y0 = 0.032f * float(H_H), crop_y1 = 0.968f * float(H_H);
        const float sx_off = stab_dx[u], sy_off = stab_dy[u];
        for (int y = 0; y < H_H; ++y) {
            float src_y = crop_y0 + (float(y) / float(H_H - 1)) * (crop_y1 - crop_y0) - sy_off;
            for (int x = 0; x < W_H; ++x) {
                float src_x = crop_x0 + (float(x) / float(W_H - 1)) * (crop_x1 - crop_x0) - sx_off;
                stab_img[y * W_H + x] = sample_bicubic(polished.data(), W_H, H_H, src_x, src_y);
            }
        }

        // Mild large-scale local contrast leveling (fast 256x192 Gaussian blur upsampled)
        std::vector<float> small_s(N_256), small_b(N_256);
        area_downsample_f(stab_img.data(), W_H, H_H, small_s.data(), W_256, H_256);
        gaussian_blur_sep(small_s.data(), small_b.data(), W_256, H_256, 24.0f);
        for (int y = 0; y < H_H; ++y) {
            float fy = (y + 0.5f) * (float(H_256) / float(H_H)) - 0.5f;
            for (int x = 0; x < W_H; ++x) {
                float fx = (x + 0.5f) * (float(W_256) / float(W_H)) - 0.5f;
                float bg = bilerp_grid(small_b.data(), W_256, H_256, fx, fy);
                stab_img[y * W_H + x] += 0.25f * (stab_img[y * W_H + x] - bg);
            }
        }

        // Compute frame percentiles (p01, p50, p99.2)
        std::vector<float> samp;
        samp.reserve(N_H / 16);
        for (int i = 0; i < N_H; i += 16) samp.push_back(stab_img[i]);
        std::sort(samp.begin(), samp.end());
        frame_p01[u] = samp[size_t(samp.size() * 0.010)];
        frame_p50[u] = samp[size_t(samp.size() * 0.500)];
        frame_p99[u] = samp[size_t(samp.size() * 0.992)];

        // Store fused frame in int16_t
        std::vector<int16_t> qout(N_H);
        for (int i = 0; i < N_H; ++i) {
            qout[i] = int16_t(clampf(std::round(stab_img[i] * SCALE_I16), -32767.0f, 32767.0f));
        }
        fused_frames[u].swap(qout);

        #pragma omp atomic
        done_cnt++;
        if (done_cnt % 300 == 0) {
            #pragma omp critical
            {
                std::printf("  fused %d / %zu frames...\n", done_cnt, target_frames.size());
                std::fflush(stdout);
            }
        }
    }

    // Free input cleaned_frames immediately to release ~5.5 GiB RAM before encoding
    cleaned_frames.clear();
    cleaned_frames.shrink_to_fit();
    pyr256.clear();
    pyr256.shrink_to_fit();

    // Compute shot-level mean M_eff and smooth p01, p50, p99 within each shot (sigma_t = 15 frames)
    std::vector<float> sm_p01(U, 0.0f), sm_p50(U, 0.0f), sm_p99(U, 1.0f);
    for (int s = 0; s < num_shots; ++s) {
        double msum = 0;
        int mcnt = 0;
        for (int u = shots[s].u_start; u <= shots[s].u_end; ++u) {
            if (!fused_frames[u].empty()) {
                msum += frame_meff[u];
                mcnt++;
            }
        }
        shots[s].mean_meff = float(msum / std::max(1, mcnt));
    }

    for (int u : target_frames) {
        int s = shot_id[u];
        double a01 = 0, a50 = 0, a99 = 0, aw = 0;
        for (int k = std::max(shots[s].u_start, u - 45); k <= std::min(shots[s].u_end, u + 45); ++k) {
            if (fused_frames[k].empty()) continue;
            double w = std::exp(-0.5 * double((k - u) * (k - u)) / 225.0);
            a01 += w * frame_p01[k];
            a50 += w * frame_p50[k];
            a99 += w * frame_p99[k];
            aw += w;
        }
        sm_p01[u] = float(a01 / std::max(1e-9, aw));
        sm_p50[u] = float(a50 / std::max(1e-9, aw));
        sm_p99[u] = float(a99 / std::max(1e-9, aw));
    }

    // Write shot_catalog.csv & frame_map.csv (only on full / verify runs)
    if (!is_clip) {
        std::ofstream csv(out_dir + "/shot_catalog.csv");
        csv << "shot_id,u_start,u_end,n_unique_frames,start_sec,end_sec,duration_sec,median_r_S0,median_r_G,median_r_C2,chroma_gain,mean_meff,r_clip_frac\n";
        for (const auto& sh : shots) {
            csv << sh.id << "," << sh.u_start << "," << sh.u_end << ","
                << (sh.u_end - sh.u_start + 1) << ","
                << sh.start_sec << "," << sh.end_sec << "," << (sh.end_sec - sh.start_sec) << ","
                << sh.median_r_S0 << "," << sh.median_r_G << "," << sh.median_r_C2 << ","
                << sh.chroma_gain << "," << sh.mean_meff << "," << sh.r_clip_frac << "\n";
        }
        std::ofstream fmap(out_dir + "/frame_map.csv");
        fmap << "u,orig_frame_idx,repeat_count,timestamp_sec,shot_id,meff\n";
        for (int u = 0; u < U; ++u) {
            fmap << u << "," << orig_frame_idx[u] << "," << repeat_count[u] << ","
                 << (double(orig_frame_idx[u]) / IN_FPS) << "," << shot_id[u] << "," << frame_meff[u] << "\n";
        }
    }

    // Helper to tone-map a fused frame u to 16-bit grayscale (and optionally 8-bit RGB dichromatic)
    auto tone_map_frame = [&](int u, std::vector<uint16_t>& gray16, std::vector<uint8_t>* rgb8) {
        gray16.resize(N_H);
        float lo = sm_p01[u];
        float hi = sm_p99[u];
        float min_span = 5.5f * frame_sig_post[u] + 150.0f;
        float span = hi - lo;
        if (span < min_span) {
            float mid = 0.5f * (lo + hi);
            lo = mid - 0.5f * min_span;
            hi = mid + 0.5f * min_span;
            span = min_span;
        }
        const int16_t* q = fused_frames[u].data();
        for (int i = 0; i < N_H; ++i) {
            float v = q[i] * INV_SCALE_I16;
            float t = clampf((v - lo) / span, 0.0f, 1.0f);
            // Smooth filmic S-curve + gamma 0.92
            float g = std::pow(t, 0.92f);
            float sc = g * g * (3.0f - 2.0f * g);
            float out = 0.72f * g + 0.28f * sc;
            gray16[i] = uint16_t(clampf(std::round(out * 65535.0f), 0.0f, 65535.0f));
        }

        if (rgb8) {
            rgb8->resize(N_H * 3);
            int s = shot_id[u];
            float cgain = shots[s].chroma_gain;
            // Compute robust std of c2_orth[u]
            double c2_var = 0.0;
            for (int i = 0; i < N_128; ++i) c2_var += double(c2_orth[u][i]) * c2_orth[u][i];
            float c2_std = float(std::sqrt(c2_var / N_128) + 1e-3);
            const float crop_x0 = 0.032f * float(W_H), crop_x1 = 0.968f * float(W_H);
            const float crop_y0 = 0.032f * float(H_H), crop_y1 = 0.968f * float(H_H);
            const float sx_off = stab_dx[u], sy_off = stab_dy[u];

            for (int y = 0; y < H_H; ++y) {
                float src_y = crop_y0 + (float(y) / float(H_H - 1)) * (crop_y1 - crop_y0) - sy_off;
                float cy = (src_y + 0.5f) * (float(H_128) / float(H_H)) - 0.5f;
                for (int x = 0; x < W_H; ++x) {
                    float src_x = crop_x0 + (float(x) / float(W_H - 1)) * (crop_x1 - crop_x0) - sx_off;
                    float cx = (src_x + 0.5f) * (float(W_128) / float(W_H)) - 0.5f;
                    float Y = float(gray16[y * W_H + x]) / 257.0f;
                    float c_val = bilerp_grid(c2_orth[u].data(), W_128, H_128, cx, cy) / (2.2f * c2_std);
                    c_val = clampf(c_val, -1.0f, 1.0f) * cgain;
                    // Physical mapping: +C2 (higher G than B -> yellow dye absorbing blue) = warm amber/gold;
                    // -C2 (higher B than G -> cool blue/sky/cyan) = cool slate blue. Max excursion +-16 in 8-bit YUV!
                    // Also taper chroma softly in deep blacks & bright white highlights (wedding dress stays pure white!)
                    float luma_mask = std::sin(3.14159265f * clampf(Y / 255.0f, 0.0f, 1.0f));
                    float cb = -14.0f * c_val * luma_mask;
                    float cr = +11.0f * c_val * luma_mask;
                    float R = clampf(Y + 1.402f * cr, 0.0f, 255.0f);
                    float G = clampf(Y - 0.344136f * cb - 0.714136f * cr, 0.0f, 255.0f);
                    float B = clampf(Y + 1.772f * cb, 0.0f, 255.0f);
                    int idx = (y * W_H + x) * 3;
                    (*rgb8)[idx] = uint8_t(std::round(R));
                    (*rgb8)[idx + 1] = uint8_t(std::round(G));
                    (*rgb8)[idx + 2] = uint8_t(std::round(B));
                }
            }
        }
    };

    char size_h_str[32], scale_full_str[32], in_fps_str[32];
    std::snprintf(size_h_str, sizeof(size_h_str), "%dx%d", W_H, H_H);
    std::snprintf(scale_full_str, sizeof(scale_full_str), "%d:%d", W_FULL, H_FULL);
    std::snprintf(in_fps_str, sizeof(in_fps_str), "%.6f", IN_FPS);

    if (is_clip) {
        char fps_str[32];
        std::snprintf(fps_str, sizeof(fps_str), "%.6f", native_fps);
        std::string out_mp4 = out_dir + "/" + (out_prefix.empty() ? ("clip_" + prof.name) : out_prefix) + ".mp4";
        std::string enc_cmd = "ffmpeg -hide_banner -loglevel warning -y -f rawvideo -pix_fmt gray16le -s " +
                              std::string(size_h_str) + " -r " + std::string(fps_str) +
                              " -i - -vf \"format=yuv420p\" "
                              "-c:v libx264 -preset medium -crf 16 -movflags +faststart \"" + out_mp4 + "\"";
        FILE* ep = popen(enc_cmd.c_str(), "w");
        if (!ep) return 1;
        std::vector<uint16_t> g16;
        for (int u = 0; u < U; ++u) {
            tone_map_frame(u, g16, nullptr);
            std::fwrite(g16.data(), 2, N_H, ep);
        }
        if (pclose(ep) != 0) return 1;
        std::printf("[Clip Done] Wrote %s (%d unique frames @ %.3f fps)\n", out_mp4.c_str(), U, native_fps);
        return 0;
    }

    if (verify_only) {
        for (float sec : verify_secs) {
            if (sec >= total_duration_sec) continue;
            int best_u = 0;
            float best_d = 1e9f;
            for (int u = 0; u < U; ++u) {
                float d = std::fabs(float(double(orig_frame_idx[u]) / IN_FPS) - sec);
                if (d < best_d) {
                    best_d = d;
                    best_u = u;
                }
            }
            std::vector<uint16_t> g16;
            std::vector<uint8_t> rgb8;
            tone_map_frame(best_u, g16, &rgb8);
            char fn[256];
            int isec = int(std::round(sec));
            std::snprintf(fn, sizeof(fn), "%s/verify_%02dm%02ds.pgm", out_dir.c_str(), isec / 60, isec % 60);
            write_pgm16(fn, g16.data(), W_H, H_H);
            std::snprintf(fn, sizeof(fn), "%s/verify_dichro_%02dm%02ds.ppm", out_dir.c_str(), isec / 60, isec % 60);
            write_ppm8(fn, rgb8.data(), W_H, H_H);
            std::printf("[Verify] Saved %02d:%02d (u=%d, orig_f=%d, shot=%d, r_S0=%.3f, r_C2=%.3f, Meff=%.2f)\n",
                        isec / 60, isec % 60, best_u, orig_frame_idx[best_u], shot_id[best_u],
                        shots[shot_id[best_u]].median_r_S0, shots[shot_id[best_u]].median_r_C2, frame_meff[best_u]);
        }
        std::printf("[Verify-Only] Verification keyframes and shot_catalog.csv ready.\n");
        return 0;
    }

    // Phase E: Encode Full Deliverables via FFmpeg pipes (Lanczos upscale W_H x H_H -> W_FULL x H_FULL)
    char fps_str[32];
    std::snprintf(fps_str, sizeof(fps_str), "%.6f", native_fps);

    std::string suf = "_" + prof.name;
    std::string crf_str = (prof.guided_rad == 0) ? "18" : "15";

    // 1. Native deduplicated monochrome master
    std::printf("[Phase E 1/3] Encoding native %.4f fps monochrome master (%s, profile=%s, crf=%s)...\n",
                native_fps, scale_full_str, prof.name.c_str(), crf_str.c_str());
    std::fflush(stdout);
    {
        std::string enc_cmd = "ffmpeg -hide_banner -loglevel warning -y -f rawvideo -pix_fmt gray16le -s " +
                              std::string(size_h_str) + " -r " + std::string(fps_str) +
                              " -i - -vf \"scale=" + std::string(scale_full_str) + ":flags=lanczos,format=yuv420p\" "
                              "-c:v libx264 -preset slow -crf " + crf_str + " -movflags +faststart \"" +
                              out_dir + "/restored_native_fps" + suf + ".mp4\"";
        FILE* ep = popen(enc_cmd.c_str(), "w");
        if (!ep) return 1;
        std::vector<uint16_t> g16;
        for (int u = 0; u < U; ++u) {
            tone_map_frame(u, g16, nullptr);
            std::fwrite(g16.data(), 2, N_H, ep);
        }
        if (pclose(ep) != 0) {
            std::fprintf(stderr, "ERROR: ffmpeg encode native fps failed\n");
            return 1;
        }
    }

    // 2. Exact input-fps frame-synchronized monochrome master
    std::printf("[Phase E 2/3] Encoding exact %.3f fps frame-sync monochrome master (%d frames, %s)...\n",
                IN_FPS, total_in_frames, scale_full_str);
    std::fflush(stdout);
    {
        std::string enc_cmd = "ffmpeg -hide_banner -loglevel warning -y -f rawvideo -pix_fmt gray16le -s " +
                              std::string(size_h_str) + " -r " + std::string(in_fps_str) +
                              " -i - -vf \"scale=" + std::string(scale_full_str) + ":flags=lanczos,format=yuv420p\" "
                              "-c:v libx264 -preset slow -crf " + crf_str + " -movflags +faststart \"" +
                              out_dir + "/restored_sync_fps" + suf + ".mp4\"";
        FILE* ep = popen(enc_cmd.c_str(), "w");
        if (!ep) return 1;
        std::vector<uint16_t> g16;
        for (int u = 0; u < U; ++u) {
            tone_map_frame(u, g16, nullptr);
            for (int r = 0; r < repeat_count[u]; ++r) {
                std::fwrite(g16.data(), 2, N_H, ep);
            }
        }
        if (pclose(ep) != 0) {
            std::fprintf(stderr, "ERROR: ffmpeg encode sync fps failed\n");
            return 1;
        }
    }

    // 3. Experimental 2-emulsion-layer dichromatic color version (native fps)
    std::printf("[Phase E 3/3] Encoding experimental 2-emulsion-layer dichromatic version (%s)...\n", scale_full_str);
    std::fflush(stdout);
    {
        std::string enc_cmd = "ffmpeg -hide_banner -loglevel warning -y -f rawvideo -pix_fmt rgb24 -s " +
                              std::string(size_h_str) + " -r " + std::string(fps_str) +
                              " -i - -vf \"scale=" + std::string(scale_full_str) + ":flags=lanczos,format=yuv420p\" "
                              "-c:v libx264 -preset slow -crf " + crf_str + " -movflags +faststart \"" +
                              out_dir + "/restored_dichromatic" + suf + ".mp4\"";
        FILE* ep = popen(enc_cmd.c_str(), "w");
        if (!ep) return 1;
        std::vector<uint16_t> g16;
        std::vector<uint8_t> rgb8;
        for (int u = 0; u < U; ++u) {
            tone_map_frame(u, g16, &rgb8);
            std::fwrite(rgb8.data(), 1, N_H * 3, ep);
        }
        if (pclose(ep) != 0) {
            std::fprintf(stderr, "ERROR: ffmpeg encode dichromatic failed\n");
            return 1;
        }
    }

    std::printf("[Done] All engine outputs written cleanly to %s\n", out_dir.c_str());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    // Parse optional geometry flags (--width W --height H --fps FPS --duration SEC) anywhere on CLI
    int w = 2048, h = 1536;
    double fps = 25.0, dur = 205.72;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--width" && i + 1 < argc) { w = std::atoi(argv[++i]); }
        else if (a == "--height" && i + 1 < argc) { h = std::atoi(argv[++i]); }
        else if (a == "--fps" && i + 1 < argc) { fps = std::atof(argv[++i]); }
        else if (a == "--duration" && i + 1 < argc) { dur = std::atof(argv[++i]); }
        else { pos.push_back(a); }
    }
    init_geom(w, h, fps, dur);

    if (pos.size() < 3) {
        std::fprintf(stderr,
            "Super 8 Cross-Layer Emulsion Rescue Engine (Zero-AI Signal Processing)\n"
            "Usage:\n"
            "  %s [--width W --height H --fps FPS --duration SEC] calibrate <color.mov> <calib.bin>\n"
            "  %s [--width W --height H --fps FPS --duration SEC] verify    <color.mov> <calib.bin> <out_dir> [profile]\n"
            "  %s [--width W --height H --fps FPS --duration SEC] full      <color.mov> <calib.bin> <out_dir> [profile]\n"
            "  %s [--width W --height H --fps FPS --duration SEC] clip      <color.mov> <calib.bin> <out_dir> <profile> <start_sec> <dur_sec> <out_prefix>\n"
            "Profiles: sharp_grain (default) | balanced_grain | smooth | raw_3f_grain\n",
            argv[0], argv[0], argv[0], argv[0]);
        return 1;
    }

    const std::string& mode = pos[0];
    if (mode == "calibrate") {
        return run_calibrate(pos[1], pos[2]);
    } else if (mode == "verify" && pos.size() >= 4) {
        GrainProfile prof = (pos.size() >= 5) ? get_profile(pos[4]) : get_profile("sharp_grain");
        return run_restore(pos[1], pos[2], pos[3], true, prof);
    } else if (mode == "full" && pos.size() >= 4) {
        GrainProfile prof = (pos.size() >= 5) ? get_profile(pos[4]) : get_profile("sharp_grain");
        return run_restore(pos[1], pos[2], pos[3], false, prof);
    } else if (mode == "clip" && pos.size() >= 8) {
        GrainProfile prof = get_profile(pos[4]);
        double ss = std::atof(pos[5].c_str());
        double cdur = std::atof(pos[6].c_str());
        return run_restore(pos[1], pos[2], pos[3], false, prof, ss, cdur, pos[7]);
    }
    std::fprintf(stderr, "Invalid arguments.\n");
    return 1;
}
