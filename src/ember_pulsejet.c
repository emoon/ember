// ember_pulsejet.c — Pure C11 Pulsejet v0.1 perceptual audio decoder.
//
// Format and algorithm derived from Logicoma's MIT-licensed pulsejet codec
// (https://github.com/logicomacorp/pulsejet), Copyright (c) 2021 Logicoma
// (see ember/THIRD_PARTY_NOTICES.md for the full MIT license text), ported
// to zero-allocation C11 with hostile-input bounds validation (ADR 0006)
// and FFT-accelerated DCT-IV / IMDCT.

#include "ember_pulsejet.h"

#include <math.h>
#include <string.h>

#define PJ_PI 3.14159265358979323846
#define PJ_HALF_PI 1.57079632679489661923

static const uint8_t k_band_to_num_bins[EMBER_PULSEJET_NUM_BANDS] = {
    8u, 8u, 8u, 8u, 8u, 8u, 8u, 8u, 16u, 16u, 24u, 32u, 32u, 40u, 48u, 64u, 80u, 120u, 144u, 176u,
};

const uint8_t* ember_pulsejet_band_bins(void) {
    return k_band_to_num_bins;
}

static uint16_t rd_u16_le(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static float vorbis_window(float n_plus_half, uint32_t size) {
    float s = sinf((float)PJ_PI / (float)size * n_plus_half);
    return sinf((float)PJ_HALF_PI * s * s);
}

static float mdct_window_start(uint32_t n, float n_plus_half, uint32_t size) {
    uint32_t short_off = EMBER_PULSEJET_LONG_WINDOW * 3u / 4u - EMBER_PULSEJET_SHORT_WINDOW / 4u;
    if (n >= short_off + EMBER_PULSEJET_SHORT_WINDOW / 2u) {
        return 0.0f;
    }
    if (n >= short_off) {
        return 1.0f - vorbis_window(n_plus_half - (float)short_off, EMBER_PULSEJET_SHORT_WINDOW);
    }
    if (n >= EMBER_PULSEJET_LONG_WINDOW / 2u) {
        return 1.0f;
    }
    return vorbis_window(n_plus_half, size);
}

static float mdct_window_stop(uint32_t n, float n_plus_half, uint32_t size) {
    uint32_t short_off = EMBER_PULSEJET_LONG_WINDOW / 4u - EMBER_PULSEJET_SHORT_WINDOW / 4u;
    if (n < short_off) {
        return 0.0f;
    }
    if (n < short_off + EMBER_PULSEJET_SHORT_WINDOW / 2u) {
        return vorbis_window(n_plus_half - (float)short_off, EMBER_PULSEJET_SHORT_WINDOW);
    }
    if (n < EMBER_PULSEJET_LONG_WINDOW / 2u) {
        return 1.0f;
    }
    return vorbis_window(n_plus_half, size);
}

float ember_pulsejet_mdct_window(uint32_t n, uint32_t size, uint8_t mode) {
    float n_plus_half = (float)n + 0.5f;
    if (mode == EMBER_PJ_WIN_START) {
        return mdct_window_start(n, n_plus_half, size);
    }
    if (mode == EMBER_PJ_WIN_STOP) {
        return mdct_window_stop(n, n_plus_half, size);
    }
    return vorbis_window(n_plus_half, size);
}

// ---- Radix-2 complex FFT + DCT-IV (M = 128 or 1024) ----------------------

static void fft_bit_reverse(float* re, float* im, uint32_t n) {
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            float tr = re[i];
            float ti = im[i];
            re[i] = re[j];
            im[i] = im[j];
            re[j] = tr;
            im[j] = ti;
        }
    }
}

static void fft_butterfly_stage(float* re, float* im, uint32_t n, uint32_t len) {
    uint32_t half = len >> 1;
    double ang = -2.0 * PJ_PI / (double)len;
    double wstep_r = cos(ang);
    double wstep_i = sin(ang);
    for (uint32_t i = 0u; i < n; i += len) {
        double wr = 1.0;
        double wi = 0.0;
        for (uint32_t j = 0u; j < half; j++) {
            uint32_t u = i + j;
            uint32_t v = u + half;
            float vr = (float)(re[v] * wr - im[v] * wi);
            float vi = (float)(re[v] * wi + im[v] * wr);
            re[v] = re[u] - vr;
            im[v] = im[u] - vi;
            re[u] += vr;
            im[u] += vi;
            double nwr = wr * wstep_r - wi * wstep_i;
            wi = wr * wstep_i + wi * wstep_r;
            wr = nwr;
        }
    }
}

static void fft_radix2_inplace(float* re, float* im, uint32_t n) {
    fft_bit_reverse(re, im, n);
    for (uint32_t len = 2u; len <= n; len <<= 1) {
        fft_butterfly_stage(re, im, n, len);
    }
}

void ember_pulsejet_dct4(float* out, const float* in, uint32_t m) {
    float re[EMBER_PULSEJET_FRAME_SIZE / 2u];
    float im[EMBER_PULSEJET_FRAME_SIZE / 2u];
    float tw_c[EMBER_PULSEJET_FRAME_SIZE / 2u];
    float tw_s[EMBER_PULSEJET_FRAME_SIZE / 2u];
    uint32_t k = m >> 1;
    double scale = -PJ_PI / (double)m;

    for (uint32_t j = 0u; j < k; j++) {
        double a = scale * ((double)j + 0.125);
        float c = (float)cos(a);
        float s = (float)sin(a);
        tw_c[j] = c;
        tw_s[j] = s;
        float x0 = in[2u * j];
        float x1 = in[m - 1u - 2u * j];
        re[j] = x0 * c - x1 * s;
        im[j] = x0 * s + x1 * c;
    }

    fft_radix2_inplace(re, im, k);

    for (uint32_t idx = 0u; idx < k; idx++) {
        float c = tw_c[idx];
        float s = tw_s[idx];
        float vr = re[idx] * c - im[idx] * s;
        float vi = re[idx] * s + im[idx] * c;
        out[2u * idx] = vr;
        out[m - 1u - 2u * idx] = -vi;
    }
}

static float imdct_unfold_sample(const float* c, uint32_t n, uint32_t half_m, float norm) {
    if (n < half_m) {
        return norm * c[n + half_m];
    }
    if (n < 3u * half_m) {
        return -norm * c[3u * half_m - 1u - n];
    }
    return -norm * c[n - 3u * half_m];
}

static void imdct_accumulate(float* ola, uint32_t win_off, const float* bins, uint32_t win_size, uint8_t mode) {
    uint32_t m = win_size >> 1;
    uint32_t half_m = m >> 1;
    float c[EMBER_PULSEJET_FRAME_SIZE];
    ember_pulsejet_dct4(c, bins, m);

    float norm = 2.0f / (float)m;
    for (uint32_t n = 0u; n < win_size; n++) {
        float sample = imdct_unfold_sample(c, n, half_m, norm);
        ola[win_off + n] += sample * ember_pulsejet_mdct_window(n, win_size, mode);
    }
}

// ---- Stream validation ---------------------------------------------------

typedef struct {
    uint32_t num_frames;
    uint32_t total_frames;
    const uint8_t* win_modes;
    const int8_t* bin_q;
    const uint8_t* energy_res;
} PjStreamView;

static int parse_stream_header(const uint8_t* src, uint32_t src_bytes, uint32_t* out_num_frames) {
    if (!src || src_bytes < EMBER_PULSEJET_HEADER_BYTES || memcmp(src, "PLSJ", 4) != 0) {
        return -1;
    }
    if (rd_u16_le(src + 4u) != 0u || rd_u16_le(src + 6u) != 1u) {
        return -1;
    }
    uint32_t num_frames = (uint32_t)rd_u16_le(src + 8u);
    if (num_frames == 0u || num_frames > EMBER_PULSEJET_MAX_FRAMES) {
        return -1;
    }
    *out_num_frames = num_frames;
    return 0;
}

static int measure_energy_bytes(const uint8_t* modes, uint32_t total_frames, uint64_t* out_bytes) {
    uint64_t energy_bytes = 0u;
    for (uint32_t f = 0u; f < total_frames; f++) {
        uint8_t m = modes[f];
        if (m > EMBER_PJ_WIN_STOP) {
            return -1;
        }
        uint32_t nsub = (m == EMBER_PJ_WIN_SHORT) ? EMBER_PULSEJET_SHORT_PER_FRAME : 1u;
        energy_bytes += (uint64_t)nsub * EMBER_PULSEJET_NUM_BANDS;
    }
    *out_bytes = energy_bytes;
    return 0;
}

static int parse_stream(const uint8_t* src, uint32_t src_bytes, PjStreamView* out) {
    uint32_t num_frames = 0u;
    if (parse_stream_header(src, src_bytes, &num_frames) != 0) {
        return -1;
    }
    uint32_t total_frames = num_frames + 1u;
    uint64_t off_modes = EMBER_PULSEJET_HEADER_BYTES;
    uint64_t off_bins = off_modes + (uint64_t)total_frames;
    uint64_t off_energy = off_bins + (uint64_t)total_frames * (uint64_t)EMBER_PULSEJET_TOTAL_BINS;
    if (off_energy > (uint64_t)src_bytes) {
        return -1;
    }

    const uint8_t* modes = src + off_modes;
    uint64_t energy_bytes = 0u;
    if (measure_energy_bytes(modes, total_frames, &energy_bytes) != 0 || off_energy + energy_bytes > (uint64_t)src_bytes) {
        return -1;
    }

    out->num_frames = num_frames;
    out->total_frames = total_frames;
    out->win_modes = modes;
    out->bin_q = (const int8_t*)(src + off_bins);
    out->energy_res = src + off_energy;
    return 0;
}

int ember_pulsejet_probe(const uint8_t* src, uint32_t src_bytes, uint32_t* out_samples) {
    PjStreamView view;
    if (parse_stream(src, src_bytes, &view) != 0) {
        return -1;
    }
    if (out_samples) {
        *out_samples = view.num_frames * EMBER_PULSEJET_FRAME_SIZE;
    }
    return 0;
}

// ---- Band & frame decoding -----------------------------------------------

static uint32_t load_band_bins(float* band_bins, uint32_t num_bins, const int8_t** io_bin_q) {
    uint32_t num_nonzero = 0u;
    const int8_t* q = *io_bin_q;
    for (uint32_t b = 0u; b < num_bins; b++) {
        int8_t v = *q++;
        num_nonzero += (v != 0) ? 1u : 0u;
        band_bins[b] = (float)v;
    }
    *io_bin_q = q;
    return num_nonzero;
}

static void apply_noise_fill(float* band_bins, uint32_t num_bins, uint32_t num_nonzero, uint32_t* io_lcg) {
    float bin_fill = (float)num_nonzero / (float)num_bins;
    if (bin_fill >= 0.1f) {
        return;
    }
    float sparsity = (0.1f - bin_fill) / 0.1f;
    float gain = sparsity * sparsity;
    uint32_t lcg = *io_lcg;
    for (uint32_t b = 0u; b < num_bins; b++) {
        float noise = (float)(int8_t)(lcg >> 16) / 127.0f;
        band_bins[b] += noise * gain;
        lcg = lcg * 1664525u + 1013904223u;
    }
    *io_lcg = lcg;
}

static void decode_band(float* band_bins, uint32_t num_bins, const int8_t** io_bin_q, uint8_t energy_res,
                        uint8_t* io_energy_pred, uint32_t* io_lcg) {
    uint32_t num_nonzero = load_band_bins(band_bins, num_bins, io_bin_q);
    apply_noise_fill(band_bins, num_bins, num_nonzero, io_lcg);

    uint8_t q_energy = (uint8_t)(*io_energy_pred + energy_res);
    *io_energy_pred = q_energy;
    float band_energy = exp2f((float)q_energy / 64.0f * 40.0f - 20.0f) * (float)num_bins;
    if (!isfinite(band_energy)) {
        band_energy = 0.0f;
    }

    float bin_energy = 1e-27f;
    for (uint32_t b = 0u; b < num_bins; b++) {
        bin_energy += band_bins[b] * band_bins[b];
    }
    float scale = band_energy / sqrtf(bin_energy);
    for (uint32_t b = 0u; b < num_bins; b++) {
        band_bins[b] *= scale;
    }
}

static void decode_frame(uint8_t mode, const int8_t** io_bin_q, const uint8_t** io_energy_res,
                         uint8_t energy_preds[EMBER_PULSEJET_NUM_BANDS], uint32_t* io_lcg,
                         float ola[EMBER_PULSEJET_LONG_WINDOW]) {
    uint32_t num_sub = (mode == EMBER_PJ_WIN_SHORT) ? EMBER_PULSEJET_SHORT_PER_FRAME : 1u;
    uint32_t base_off
        = (mode == EMBER_PJ_WIN_SHORT) ? (EMBER_PULSEJET_LONG_WINDOW / 4u - EMBER_PULSEJET_SHORT_WINDOW / 4u) : 0u;
    uint32_t win_size = (mode == EMBER_PJ_WIN_SHORT) ? EMBER_PULSEJET_SHORT_WINDOW : EMBER_PULSEJET_LONG_WINDOW;

    for (uint32_t s = 0u; s < num_sub; s++) {
        float window_bins[EMBER_PULSEJET_FRAME_SIZE];
        memset(window_bins, 0, sizeof(window_bins));
        float* band_ptr = window_bins;
        for (uint32_t band = 0u; band < EMBER_PULSEJET_NUM_BANDS; band++) {
            uint32_t nbins = k_band_to_num_bins[band] / num_sub;
            uint8_t res = *(*io_energy_res)++;
            decode_band(band_ptr, nbins, io_bin_q, res, &energy_preds[band], io_lcg);
            band_ptr += nbins;
        }
        uint32_t win_off = base_off + s * (win_size >> 1);
        imdct_accumulate(ola, win_off, window_bins, win_size, mode);
    }
}

static int spans_overlap_u64(uint64_t a_start, uint64_t a_len, uint64_t b_start, uint64_t b_len) {
    return a_len != 0u && b_len != 0u && a_start < b_start + b_len && b_start < a_start + a_len;
}

static uint32_t render_decoded_frames(const PjStreamView* view, uint8_t* dst_bytes, uint32_t want) {
    float ola[EMBER_PULSEJET_LONG_WINDOW];
    memset(ola, 0, sizeof(ola));
    uint8_t energy_preds[EMBER_PULSEJET_NUM_BANDS];
    memset(energy_preds, 0, sizeof(energy_preds));
    uint32_t lcg = 0u;
    const int8_t* bin_q = view->bin_q;
    const uint8_t* energy_res = view->energy_res;

    uint32_t produced = 0u;
    for (uint32_t f = 0u; f < view->total_frames && produced < want; f++) {
        decode_frame(view->win_modes[f], &bin_q, &energy_res, energy_preds, &lcg, ola);
        if (f >= 1u) {
            uint32_t rem = want - produced;
            uint32_t take = (rem < EMBER_PULSEJET_FRAME_SIZE) ? rem : EMBER_PULSEJET_FRAME_SIZE;
            memcpy(dst_bytes + (size_t)produced * sizeof(float), ola, (size_t)take * sizeof(float));
            produced += take;
        }
        memmove(ola, ola + EMBER_PULSEJET_FRAME_SIZE, EMBER_PULSEJET_FRAME_SIZE * sizeof(float));
        memset(ola + EMBER_PULSEJET_FRAME_SIZE, 0, EMBER_PULSEJET_FRAME_SIZE * sizeof(float));
    }
    return produced;
}

static int decode_stream_bytes(const uint8_t* src, uint32_t src_bytes, uint8_t* dst_bytes, uint32_t dst_samples,
                               uint32_t* out_decoded) {
    PjStreamView view;
    if (parse_stream(src, src_bytes, &view) != 0) {
        return -1;
    }
    if (dst_samples > 0u && !dst_bytes) {
        return -1;
    }
    if (dst_samples > 0u
        && spans_overlap_u64((uint64_t)(uintptr_t)src, (uint64_t)src_bytes, (uint64_t)(uintptr_t)dst_bytes,
                             (uint64_t)dst_samples * sizeof(float))) {
        return -1;
    }
    uint32_t stream_samples = view.num_frames * EMBER_PULSEJET_FRAME_SIZE;
    uint32_t want = (dst_samples < stream_samples) ? dst_samples : stream_samples;
    uint32_t produced = (want > 0u) ? render_decoded_frames(&view, dst_bytes, want) : 0u;
    if (out_decoded) {
        *out_decoded = produced;
    }
    return 0;
}

int ember_pulsejet_decode(const uint8_t* src, uint32_t src_bytes, float* dst, uint32_t dst_samples,
                          uint32_t* out_decoded) {
    return decode_stream_bytes(src, src_bytes, (uint8_t*)dst, dst_samples, out_decoded);
}

static int guest_span_ok(uint64_t mem_size, uint32_t va, uint64_t len) {
    return (uint64_t)va <= mem_size && len <= mem_size - (uint64_t)va;
}

static int guest_req_valid(const EmPulsejetGuestReq* req) {
    if (!req || !req->mem) {
        return 0;
    }
    if (req->src_bytes < 0 || req->dst_samples < 0) {
        return 0;
    }
    uint64_t src_len = (uint64_t)(uint32_t)req->src_bytes;
    uint64_t dst_bytes = (uint64_t)(uint32_t)req->dst_samples * sizeof(float);
    return guest_span_ok(req->mem_size, req->src_va, src_len) && guest_span_ok(req->mem_size, req->dst_va, dst_bytes);
}

int ember_pulsejet_decode_guest(const EmPulsejetGuestReq* req, int32_t* out_decoded) {
    if (!out_decoded || !guest_req_valid(req)) {
        return -1;
    }
    if (req->src_bytes == 0 || req->dst_samples == 0) {
        *out_decoded = 0;
        return 0;
    }
    uint32_t produced = 0u;
    if (decode_stream_bytes(req->mem + req->src_va, (uint32_t)req->src_bytes, req->mem + req->dst_va,
                            (uint32_t)req->dst_samples, &produced)
        != 0) {
        return -1;
    }
    *out_decoded = (int32_t)produced;
    return 0;
}
