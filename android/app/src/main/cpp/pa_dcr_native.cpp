#include <jni.h>
#include <android/bitmap.h>
#include <android/log.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "ColorAlignNative", __VA_ARGS__)

namespace {

struct Vec3 {
    float x, y, z;
};

inline float clamp01(float v) { return std::max(0.0f, std::min(1.0f, v)); }

inline float srgbToLinear(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

inline float linearToSrgb(float c) {
    c = clamp01(c);
    return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
}

inline float labF(float t) {
    return (t > 0.008856f) ? std::cbrt(t) : (7.787f * t + 16.0f / 116.0f);
}

inline Vec3 rgbToLab(const Vec3& rgb) {
    float r = srgbToLinear(rgb.x);
    float g = srgbToLinear(rgb.y);
    float b = srgbToLinear(rgb.z);
    float X = (0.4124564f * r + 0.3575761f * g + 0.1804375f * b) / 0.95047f;
    float Y = (0.2126729f * r + 0.7151522f * g + 0.0721750f * b) / 1.00000f;
    float Z = (0.0193339f * r + 0.1191920f * g + 0.9503041f * b) / 1.08883f;
    float fx = labF(X), fy = labF(Y), fz = labF(Z);
    return {116.0f * fy - 16.0f, 500.0f * (fx - fy), 200.0f * (fy - fz)};
}

struct Curve1D {
    std::vector<float> kx;
    std::vector<float> ky;

    float eval(float v) const {
        v = clamp01(v);
        if (kx.size() < 2) return v;
        if (v <= kx.front()) return ky.front();
        if (v >= kx.back()) return ky.back();
        auto it = std::upper_bound(kx.begin(), kx.end(), v);
        size_t idx = static_cast<size_t>(std::distance(kx.begin(), it)) - 1;
        float t = (v - kx[idx]) / std::max(1e-6f, kx[idx + 1] - kx[idx]);
        return clamp01(ky[idx] + t * (ky[idx + 1] - ky[idx]));
    }
};

Curve1D fitMonotone1D(const std::vector<float>& x_vals, const std::vector<float>& y_vals, int n_bins = 7, float shrink = 0.08f) {
    size_t n = x_vals.size();
    if (n < 12) return {{0.0f, 1.0f}, {0.0f, 1.0f}};
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return x_vals[a] < x_vals[b]; });

    int n_seg = std::min(n_bins, std::max(3, static_cast<int>(n) / 12));
    std::vector<float> xs, ys;
    for (int k = 0; k < n_seg; ++k) {
        size_t s = (k * n) / n_seg;
        size_t e = ((k + 1) * n) / n_seg;
        if (e <= s) continue;
        float xv = x_vals[order[(s + e) / 2]];
        float sum_y = 0.0f;
        for (size_t i = s; i < e; ++i) sum_y += y_vals[order[i]];
        float yv = sum_y / static_cast<float>(e - s);
        if (xs.empty() || xv > xs.back() + 0.015f) {
            xs.push_back(xv);
            ys.push_back(yv);
        }
    }
    if (xs.size() < 2) return {{0.0f, 1.0f}, {0.0f, 1.0f}};

    float lo_slope = std::clamp((ys[1] - ys[0]) / std::max(xs[1] - xs[0], 0.05f), 0.35f, 2.2f);
    float hi_slope = std::clamp((ys.back() - ys[ys.size() - 2]) / std::max(xs.back() - xs[xs.size() - 2], 0.05f), 0.35f, 2.2f);
    float y0 = std::clamp(ys[0] - lo_slope * xs[0], 0.0f, std::min(0.18f, ys[0]));
    float y1 = std::clamp(ys.back() + hi_slope * (1.0f - xs.back()), std::max(0.82f, ys.back()), 1.0f);
    if (xs[0] > 0.02f) {
        xs.insert(xs.begin(), 0.0f);
        ys.insert(ys.begin(), y0);
    }
    if (xs.back() < 0.98f) {
        xs.push_back(1.0f);
        ys.push_back(y1);
    }

    // PAV isotonic regression
    struct Pool { size_t s, e; float val; int cnt; };
    std::vector<Pool> pools;
    for (size_t i = 0; i < ys.size(); ++i) {
        pools.push_back({i, i + 1, ys[i], 1});
        while (pools.size() > 1 && pools[pools.size() - 2].val > pools.back().val) {
            Pool hi = pools.back(); pools.pop_back();
            Pool& lo = pools.back();
            int cnt = lo.cnt + hi.cnt;
            lo.val = (lo.val * lo.cnt + hi.val * hi.cnt) / cnt;
            lo.e = hi.e;
            lo.cnt = cnt;
        }
    }
    for (const auto& p : pools) {
        for (size_t i = p.s; i < p.e; ++i) ys[i] = p.val;
    }
    for (size_t i = 0; i < xs.size(); ++i) {
        ys[i] = clamp01((1.0f - shrink) * ys[i] + shrink * xs[i]);
        if (i > 0 && xs[i] <= xs[i - 1]) xs[i] = xs[i - 1] + 1e-4f;
    }
    return {xs, ys};
}

// Solve 3x3 linear system A * x = b
std::array<float, 3> solve3x3(float A[3][3], float b[3]) {
    float M[3][4];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) M[i][j] = A[i][j];
        M[i][3] = b[i];
    }
    for (int col = 0; col < 3; ++col) {
        int piv = col;
        for (int r = col + 1; r < 3; ++r) {
            if (std::abs(M[r][col]) > std::abs(M[piv][col])) piv = r;
        }
        if (piv != col) {
            for (int c = col; c < 4; ++c) std::swap(M[col][c], M[piv][c]);
        }
        float div = (std::abs(M[col][col]) < 1e-8f) ? 1e-8f : M[col][col];
        for (int c = col; c < 4; ++c) M[col][c] /= div;
        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            float f = M[r][col];
            for (int c = col; c < 4; ++c) M[r][c] -= f * M[col][c];
        }
    }
    return {M[0][3], M[1][3], M[2][3]};
}

struct PaDcrModel {
    std::array<Curve1D, 3> curves;
    float ccm[3][3]; // linear-domain 3x3
    float strength = 0.0f;

    Vec3 apply(const Vec3& srgb) const {
        if (strength <= 0.0f) return srgb;
        float r = srgbToLinear(curves[0].eval(srgb.x));
        float g = srgbToLinear(curves[1].eval(srgb.y));
        float b = srgbToLinear(curves[2].eval(srgb.z));
        float lr = ccm[0][0] * r + ccm[0][1] * g + ccm[0][2] * b;
        float lg = ccm[1][0] * r + ccm[1][1] * g + ccm[1][2] * b;
        float lb = ccm[2][0] * r + ccm[2][1] * g + ccm[2][2] * b;
        Vec3 out = {linearToSrgb(lr), linearToSrgb(lg), linearToSrgb(lb)};
        if (strength >= 0.999f) return out;
        return {
            clamp01(srgb.x + strength * (out.x - srgb.x)),
            clamp01(srgb.y + strength * (out.y - srgb.y)),
            clamp01(srgb.z + strength * (out.z - srgb.z))
        };
    }
};

PaDcrModel fitAlsCcm(const std::vector<Vec3>& src, const std::vector<Vec3>& dst) {
    size_t n = src.size();
    PaDcrModel model;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            model.ccm[i][j] = (i == j) ? 1.0f : 0.0f;

    float reg_scale = std::clamp(25.0f / std::max<float>(n, 1.0f), 0.5f, 4.0f);
    float reg_als = 0.05f * reg_scale;

    std::vector<float> S(n, 1.0f);
    float H[3][3] = {{1,0,0},{0,1,0},{0,0,1}};

    for (int iter = 0; iter < 4; ++iter) {
        for (int ch = 0; ch < 3; ++ch) {
            float A[3][3] = {{reg_als,0,0},{0,reg_als,0},{0,0,reg_als}};
            float b[3] = {0, 0, 0};
            b[ch] = reg_als;
            for (size_t i = 0; i < n; ++i) {
                float xs[3] = {src[i].x * S[i], src[i].y * S[i], src[i].z * S[i]};
                float yd = (ch == 0) ? dst[i].x : (ch == 1 ? dst[i].y : dst[i].z);
                for (int r = 0; r < 3; ++r) {
                    b[r] += xs[r] * yd;
                    for (int c = 0; c < 3; ++c) A[r][c] += xs[r] * xs[c];
                }
            }
            auto col = solve3x3(A, b);
            H[0][ch] = col[0]; H[1][ch] = col[1]; H[2][ch] = col[2];
        }
        for (size_t i = 0; i < n; ++i) {
            float vx = src[i].x * H[0][0] + src[i].y * H[1][0] + src[i].z * H[2][0];
            float vy = src[i].x * H[0][1] + src[i].y * H[1][1] + src[i].z * H[2][1];
            float vz = src[i].x * H[0][2] + src[i].y * H[1][2] + src[i].z * H[2][2];
            float denom = vx * vx + vy * vy + vz * vz + 1e-6f;
            float num = vx * dst[i].x + vy * dst[i].y + vz * dst[i].z;
            S[i] = std::clamp(num / denom, 0.25f, 4.0f);
        }
    }

    for (int c = 0; c < 3; ++c) {
        std::vector<float> xv(n), yv(n);
        for (size_t i = 0; i < n; ++i) {
            float s_val = (c == 0) ? src[i].x : (c == 1 ? src[i].y : src[i].z);
            xv[i] = s_val;
            yv[i] = clamp01(s_val * S[i]);
        }
        model.curves[c] = fitMonotone1D(xv, yv, 7, 0.15f);
    }

    // Linear-domain 3x3 CCM
    float reg_ccm = 0.30f * reg_scale;
    for (int ch = 0; ch < 3; ++ch) {
        float A[3][3] = {{reg_ccm,0,0},{0,reg_ccm,0},{0,0,reg_ccm}};
        float b[3] = {0, 0, 0};
        b[ch] = reg_ccm;
        for (size_t i = 0; i < n; ++i) {
            float lx[3] = {
                srgbToLinear(model.curves[0].eval(src[i].x)),
                srgbToLinear(model.curves[1].eval(src[i].y)),
                srgbToLinear(model.curves[2].eval(src[i].z))
            };
            float yd = srgbToLinear(ch == 0 ? dst[i].x : (ch == 1 ? dst[i].y : dst[i].z));
            for (int r = 0; r < 3; ++r) {
                b[r] += lx[r] * yd;
                for (int c = 0; c < 3; ++c) A[r][c] += lx[r] * lx[c];
            }
        }
        auto col = solve3x3(A, b);
        for (int j = 0; j < 3; ++j) {
            model.ccm[ch][j] = (ch == j)
                ? std::clamp(col[j], 0.65f, 1.45f)
                : std::clamp(col[j], -0.30f, 0.30f);
        }
    }
    model.strength = 1.0f;
    return model;
}

float quantileVec(std::vector<float> v, float q) {
    if (v.empty()) return 0.0f;
    size_t idx = static_cast<size_t>(std::clamp(q, 0.0f, 1.0f) * (v.size() - 1));
    std::nth_element(v.begin(), v.begin() + idx, v.end());
    return v[idx];
}

} // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_aiisp_coloralign_NativeColorAligner_alignTeleToMainNative(
        JNIEnv* env,
        jobject /* this */,
        jobject teleBitmap,
        jobject mainRefBitmap) {
    auto t0 = std::chrono::high_resolution_clock::now();

    AndroidBitmapInfo teleInfo, refInfo;
    if (AndroidBitmap_getInfo(env, teleBitmap, &teleInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
        AndroidBitmap_getInfo(env, mainRefBitmap, &refInfo) != ANDROID_BITMAP_RESULT_SUCCESS) {
        return env->NewStringUTF("error:bitmap_info");
    }
    if (teleInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        refInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888) {
        return env->NewStringUTF("error:format_not_rgba8888");
    }

    uint8_t* telePixels = nullptr;
    uint8_t* refPixels = nullptr;
    if (AndroidBitmap_lockPixels(env, teleBitmap, reinterpret_cast<void**>(&telePixels)) != ANDROID_BITMAP_RESULT_SUCCESS ||
        AndroidBitmap_lockPixels(env, mainRefBitmap, reinterpret_cast<void**>(&refPixels)) != ANDROID_BITMAP_RESULT_SUCCESS) {
        return env->NewStringUTF("error:lock_pixels");
    }

    // 1. Downsample teleBitmap to match mainRefBitmap size for fast NCC block registration
    const int rw = static_cast<int>(refInfo.width);
    const int rh = static_cast<int>(refInfo.height);
    const int tw = static_cast<int>(teleInfo.width);
    const int th = static_cast<int>(teleInfo.height);

    std::vector<Vec3> teleSmall(rw * rh), refSmall(rw * rh);
    std::vector<float> teleLuma(rw * rh), refLuma(rw * rh);
    for (int y = 0; y < rh; ++y) {
        int ty = std::clamp((y * th) / rh, 0, th - 1);
        const uint8_t* trow = telePixels + ty * teleInfo.stride;
        const uint8_t* rrow = refPixels + y * refInfo.stride;
        for (int x = 0; x < rw; ++x) {
            int tx = std::clamp((x * tw) / rw, 0, tw - 1);
            const uint8_t* tp = trow + tx * 4;
            const uint8_t* rp = rrow + x * 4;
            Vec3 ts = {tp[0] / 255.0f, tp[1] / 255.0f, tp[2] / 255.0f};
            Vec3 rs = {rp[0] / 255.0f, rp[1] / 255.0f, rp[2] / 255.0f};
            int idx = y * rw + x;
            teleSmall[idx] = ts;
            refSmall[idx] = rs;
            teleLuma[idx] = 0.2126f * ts.x + 0.7152f * ts.y + 0.0722f * ts.z;
            refLuma[idx] = 0.2126f * rs.x + 0.7152f * rs.y + 0.0722f * rs.z;
        }
    }

    // 2. Patch-based NCC registration on 8x8 grid
    struct MatchPair {
        int tx, ty, rx, ry;
        float ncc;
    };
    std::vector<MatchPair> matches;
    const int patchR = 6;   // 13x13 patch
    const int searchR = 24; // +/- 24px search radius
    const int grid = 8;
    for (int gy = 1; gy < grid; ++gy) {
        for (int gx = 1; gx < grid; ++gx) {
            int cx = (gx * rw) / (grid + 1);
            int cy = (gy * rh) / (grid + 1);
            if (cx < patchR + searchR || cx >= rw - patchR - searchR ||
                cy < patchR + searchR || cy >= rh - patchR - searchR) continue;

            // Compute template mean & std
            float tMean = 0.0f;
            int pCnt = (2 * patchR + 1) * (2 * patchR + 1);
            for (int dy = -patchR; dy <= patchR; ++dy)
                for (int dx = -patchR; dx <= patchR; ++dx)
                    tMean += teleLuma[(cy + dy) * rw + (cx + dx)];
            tMean /= pCnt;

            float tVar = 0.0f;
            for (int dy = -patchR; dy <= patchR; ++dy) {
                for (int dx = -patchR; dx <= patchR; ++dx) {
                    float d = teleLuma[(cy + dy) * rw + (cx + dx)] - tMean;
                    tVar += d * d;
                }
            }
            if (tVar < 0.02f) continue; // skip flat textureless patches
            float tStd = std::sqrt(tVar);

            float bestNcc = -1.0f;
            int bestRx = cx, bestRy = cy;
            for (int sy = -searchR; sy <= searchR; sy += 2) {
                for (int sx = -searchR; sx <= searchR; sx += 2) {
                    int rx0 = cx + sx, ry0 = cy + sy;
                    float rMean = 0.0f;
                    for (int dy = -patchR; dy <= patchR; ++dy)
                        for (int dx = -patchR; dx <= patchR; ++dx)
                            rMean += refLuma[(ry0 + dy) * rw + (rx0 + dx)];
                    rMean /= pCnt;

                    float rVar = 0.0f, cov = 0.0f;
                    for (int dy = -patchR; dy <= patchR; ++dy) {
                        for (int dx = -patchR; dx <= patchR; ++dx) {
                            float dt = teleLuma[(cy + dy) * rw + (cx + dx)] - tMean;
                            float dr = refLuma[(ry0 + dy) * rw + (rx0 + dx)] - rMean;
                            rVar += dr * dr;
                            cov += dt * dr;
                        }
                    }
                    if (rVar < 0.02f) continue;
                    float ncc = cov / (tStd * std::sqrt(rVar) + 1e-6f);
                    if (ncc > bestNcc) {
                        bestNcc = ncc;
                        bestRx = rx0;
                        bestRy = ry0;
                    }
                }
            }
            if (bestNcc > 0.55f) {
                matches.push_back({cx, cy, bestRx, bestRy, bestNcc});
            }
        }
    }

    // 3. Median-shift outlier rejection (RANSAC-like consistency)
    std::vector<Vec3> src_samples, dst_samples;
    if (matches.size() >= 6) {
        std::vector<float> dxs, dys;
        for (const auto& m : matches) {
            dxs.push_back(static_cast<float>(m.rx - m.tx));
            dys.push_back(static_cast<float>(m.ry - m.ty));
        }
        float medDx = quantileVec(dxs, 0.5f);
        float medDy = quantileVec(dys, 0.5f);
        for (const auto& m : matches) {
            float err = std::hypot((m.rx - m.tx) - medDx, (m.ry - m.ty) - medDy);
            if (err <= 10.0f) {
                Vec3 ts{0,0,0}, rs{0,0,0};
                int cnt = 0;
                for (int dy = -2; dy <= 2; ++dy) {
                    for (int dx = -2; dx <= 2; ++dx) {
                        Vec3 tc = teleSmall[(m.ty + dy) * rw + (m.tx + dx)];
                        Vec3 rc = refSmall[(m.ry + dy) * rw + (m.rx + dx)];
                        ts.x += tc.x; ts.y += tc.y; ts.z += tc.z;
                        rs.x += rc.x; rs.y += rc.y; rs.z += rc.z;
                        cnt++;
                    }
                }
                ts.x /= cnt; ts.y /= cnt; ts.z /= cnt;
                rs.x /= cnt; rs.y /= cnt; rs.z /= cnt;
                float lp = 0.2126f * ts.x + 0.7152f * ts.y + 0.0722f * ts.z;
                float lr = 0.2126f * rs.x + 0.7152f * rs.y + 0.0722f * rs.z;
                if (lp > 0.04f && lp < 0.94f && lr > 0.04f && lr < 0.94f && std::abs(lp - lr) < 0.25f) {
                    src_samples.push_back(ts);
                    dst_samples.push_back(rs);
                }
            }
        }
    }

    PaDcrModel final_model;
    bool used_full_pa_dcr = false;
    if (src_samples.size() >= 6) {
        final_model = fitAlsCcm(src_samples, dst_samples);
        final_model.strength = 1.0f;
        used_full_pa_dcr = true;
    } else {
        // Fallback: bounded linear exposure + WB if textureless
        src_samples.clear();
        dst_samples.clear();
        for (int gy = 1; gy < 13; ++gy) {
            for (int gx = 1; gx < 13; ++gx) {
                int x = (gx * rw) / 13, y = (gy * rh) / 13;
                Vec3 s = teleSmall[y * rw + x];
                Vec3 d = refSmall[y * rw + x];
                float lp = 0.2126f * s.x + 0.7152f * s.y + 0.0722f * s.z;
                float lr = 0.2126f * d.x + 0.7152f * d.y + 0.0722f * d.z;
                if (lp > 0.03f && lp < 0.95f && lr > 0.03f && lr < 0.95f) {
                    src_samples.push_back(s);
                    dst_samples.push_back(d);
                }
            }
        }
        if (src_samples.size() < 24) {
            AndroidBitmap_unlockPixels(env, mainRefBitmap);
            AndroidBitmap_unlockPixels(env, teleBitmap);
            return env->NewStringUTF("skipped:insufficient_samples");
        }
        float sum_l_src = 0.0f, sum_l_dst = 0.0f;
        std::vector<float> rg_ratios, bg_ratios;
        for (size_t i = 0; i < src_samples.size(); ++i) {
            sum_l_src += 0.2126f * src_samples[i].x + 0.7152f * src_samples[i].y + 0.0722f * src_samples[i].z;
            sum_l_dst += 0.2126f * dst_samples[i].x + 0.7152f * dst_samples[i].y + 0.0722f * dst_samples[i].z;
            if (src_samples[i].y > 0.08f && dst_samples[i].y > 0.08f) {
                rg_ratios.push_back((dst_samples[i].x / dst_samples[i].y) / std::max(0.05f, src_samples[i].x / src_samples[i].y));
                bg_ratios.push_back((dst_samples[i].z / dst_samples[i].y) / std::max(0.05f, src_samples[i].z / src_samples[i].y));
            }
        }
        float gain_luma = std::clamp(sum_l_dst / std::max(1e-4f, sum_l_src), 0.90f, 1.10f);
        float gain_r = rg_ratios.empty() ? 1.0f : std::clamp(quantileVec(rg_ratios, 0.5f), 0.90f, 1.10f);
        float gain_b = bg_ratios.empty() ? 1.0f : std::clamp(quantileVec(bg_ratios, 0.5f), 0.90f, 1.10f);
        Curve1D id_curve = {{0.0f, 1.0f}, {0.0f, 1.0f}};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                final_model.ccm[i][j] = 0.0f;
        final_model.ccm[0][0] = gain_luma * gain_r;
        final_model.ccm[1][1] = gain_luma;
        final_model.ccm[2][2] = gain_luma * gain_b;
        final_model.curves[0] = id_curve;
        final_model.curves[1] = id_curve;
        final_model.curves[2] = id_curve;
        final_model.strength = 0.85f;
    }

    // Bake 33^3 3D LUT
    constexpr int N = 33;
    std::vector<Vec3> lut(N * N * N);
    for (int r = 0; r < N; ++r) {
        for (int g = 0; g < N; ++g) {
            for (int b = 0; b < N; ++b) {
                Vec3 in = {r / float(N - 1), g / float(N - 1), b / float(N - 1)};
                lut[(r * N + g) * N + b] = final_model.apply(in);
            }
        }
    }

    // Apply 3D LUT (trilinear) in-place on teleBitmap
    for (uint32_t y = 0; y < teleInfo.height; ++y) {
        uint8_t* row = telePixels + y * teleInfo.stride;
        for (uint32_t x = 0; x < teleInfo.width; ++x) {
            uint8_t* px = row + x * 4;
            float fr = (px[0] / 255.0f) * (N - 1);
            float fg = (px[1] / 255.0f) * (N - 1);
            float fb = (px[2] / 255.0f) * (N - 1);
            int r0 = std::min(N - 2, static_cast<int>(fr));
            int g0 = std::min(N - 2, static_cast<int>(fg));
            int b0 = std::min(N - 2, static_cast<int>(fb));
            float dr = fr - r0, dg = fg - g0, db = fb - b0;

            auto at = [&](int rr, int gg, int bb) -> const Vec3& {
                return lut[(rr * N + gg) * N + bb];
            };
            const Vec3& c000 = at(r0, g0, b0);
            const Vec3& c001 = at(r0, g0, b0 + 1);
            const Vec3& c010 = at(r0, g0 + 1, b0);
            const Vec3& c011 = at(r0, g0 + 1, b0 + 1);
            const Vec3& c100 = at(r0 + 1, g0, b0);
            const Vec3& c101 = at(r0 + 1, g0, b0 + 1);
            const Vec3& c110 = at(r0 + 1, g0 + 1, b0);
            const Vec3& c111 = at(r0 + 1, g0 + 1, b0 + 1);

            auto interp = [&](float Vec3::*mem) -> uint8_t {
                float c00 = c000.*mem * (1 - db) + c001.*mem * db;
                float c01 = c010.*mem * (1 - db) + c011.*mem * db;
                float c10 = c100.*mem * (1 - db) + c101.*mem * db;
                float c11 = c110.*mem * (1 - db) + c111.*mem * db;
                float c0 = c00 * (1 - dg) + c01 * dg;
                float c1 = c10 * (1 - dg) + c11 * dg;
                float val = clamp01(c0 * (1 - dr) + c1 * dr);
                return static_cast<uint8_t>(std::round(val * 255.0f));
            };
            px[0] = interp(&Vec3::x);
            px[1] = interp(&Vec3::y);
            px[2] = interp(&Vec3::z);
        }
    }

    AndroidBitmap_unlockPixels(env, mainRefBitmap);
    AndroidBitmap_unlockPixels(env, teleBitmap);

    auto t1 = std::chrono::high_resolution_clock::now();
    long ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    std::string mode = used_full_pa_dcr
        ? ("PA-DCR(" + std::to_string(src_samples.size()) + "pt)")
        : "Fallback";
    std::string msg = mode + " (" + std::to_string(ms) + " ms)";
    LOGI("%s", msg.c_str());
    return env->NewStringUTF(msg.c_str());
}
