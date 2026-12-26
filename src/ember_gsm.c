/*
 * ember_gsm.c — Self-contained pure-C MS-GSM 6.10 (WAV49) RPE-LTP decoder.
 *
 * Implements ETSI EN 300 961 (GSM 06.10) §4.3 fixed-point decoding with
 * Microsoft WAV49 65-byte LSB-first dual-frame packing and ADR 0006 guest
 * memory bounds validation. Zero external dependencies.
 */

#include "ember_gsm.h"

#include <string.h>

typedef struct {
    int16_t larc[8];
    int16_t nc[4];
    int16_t bc[4];
    int16_t mc[4];
    int16_t xmaxc[4];
    int16_t xmc[4][13];
} GsmFrameParams;

/* ---- Exact ETSI GSM 06.10 fixed-point arithmetic (UB-free C11) ----------- */

static int16_t gsm_sat16(int32_t x) {
    if (x < -32768) {
        return -32768;
    }
    if (x > 32767) {
        return 32767;
    }
    return (int16_t)x;
}

static int16_t gsm_add(int16_t a, int16_t b) {
    return gsm_sat16((int32_t)a + (int32_t)b);
}

static int16_t gsm_sub(int16_t a, int16_t b) {
    return gsm_sat16((int32_t)a - (int32_t)b);
}

static int32_t gsm_asr32(int32_t x, int n) {
    if (x >= 0) {
        return (int32_t)((uint32_t)x >> n);
    }
    return (int32_t)(~((uint32_t)(~x) >> n));
}

static int16_t gsm_asr(int16_t a, int n) {
    if (n >= 16) {
        return a < 0 ? -1 : 0;
    }
    if (n <= -16) {
        return 0;
    }
    if (n < 0) {
        return (int16_t)((uint32_t)(uint16_t)a << (-n));
    }
    return (int16_t)gsm_asr32((int32_t)a, n);
}

static int16_t gsm_asl(int16_t a, int n) {
    if (n >= 16) {
        return 0;
    }
    if (n <= -16) {
        return a < 0 ? -1 : 0;
    }
    if (n < 0) {
        return gsm_asr(a, -n);
    }
    return (int16_t)((uint32_t)(uint16_t)a << n);
}

static int16_t gsm_mult_r(int16_t a, int16_t b) {
    if (a == -32768 && b == -32768) {
        return 32767;
    }
    int32_t prod = (int32_t)a * (int32_t)b + 16384;
    return (int16_t)gsm_asr32(prod, 15);
}

static int16_t gsm_abs(int16_t a) {
    if (a == -32768) {
        return 32767;
    }
    return a < 0 ? (int16_t)(-a) : a;
}

/* ---- WAV49 LSB-first bitstream unpacking --------------------------------- */

static uint32_t read_bits_lsb(const uint8_t* data, uint32_t* bit_pos, uint32_t nbits) {
    uint32_t bp = *bit_pos;
    uint32_t val = 0;
    for (uint32_t i = 0; i < nbits; i++) {
        uint32_t b = (uint32_t)((data[bp >> 3] >> (bp & 7u)) & 1u);
        val |= b << i;
        bp++;
    }
    *bit_pos = bp;
    return val;
}

static void unpack_wav49_frame(const uint8_t block[EMBER_GSM_BLOCK_BYTES], uint32_t bit_offset, GsmFrameParams* p) {
    static const uint8_t k_lar_bits[8] = { 6, 6, 5, 5, 4, 4, 3, 3 };
    uint32_t bp = bit_offset;

    for (int i = 0; i < 8; i++) {
        p->larc[i] = (int16_t)read_bits_lsb(block, &bp, k_lar_bits[i]);
    }
    for (int sf = 0; sf < 4; sf++) {
        p->nc[sf] = (int16_t)read_bits_lsb(block, &bp, 7);
        p->bc[sf] = (int16_t)read_bits_lsb(block, &bp, 2);
        p->mc[sf] = (int16_t)read_bits_lsb(block, &bp, 2);
        p->xmaxc[sf] = (int16_t)read_bits_lsb(block, &bp, 6);
        for (int i = 0; i < 13; i++) {
            p->xmc[sf][i] = (int16_t)read_bits_lsb(block, &bp, 3);
        }
    }
}

/* ---- RPE decoding (ETSI GSM 06.10 §4.2.15–4.2.17) ------------------------ */

static void xmaxc_to_exp_mant(int16_t xmaxc, int16_t* exp_out, int16_t* mant_out) {
    int16_t exp = 0;
    if (xmaxc > 15) {
        exp = (int16_t)(gsm_asr(xmaxc, 3) - 1);
    }
    int16_t mant = (int16_t)(xmaxc - gsm_asl(exp, 3));
    if (mant == 0) {
        exp = -4;
        mant = 7;
    } else {
        while (mant <= 7) {
            mant = (int16_t)((mant << 1) | 1);
            exp--;
        }
        mant = (int16_t)(mant - 8);
    }
    *exp_out = exp;
    *mant_out = mant;
}

static void rpe_decode_subframe(int16_t xmaxc, int16_t mc, const int16_t xmc[13], int16_t erp[40]) {
    static const int16_t k_fac[8] = { 18431, 20479, 22527, 24575, 26623, 28671, 30719, 32767 };
    int16_t exp = 0;
    int16_t mant = 0;
    xmaxc_to_exp_mant(xmaxc, &exp, &mant);

    int16_t temp1 = k_fac[mant & 7];
    int16_t temp2 = gsm_sub(6, exp);
    int16_t temp3 = gsm_asl(1, gsm_sub(temp2, 1));

    memset(erp, 0, 40 * sizeof(int16_t));
    for (int i = 0; i < 13; i++) {
        int16_t t = (int16_t)((xmc[i] << 1) - 7);
        t = gsm_asl(t, 12);
        t = gsm_mult_r(temp1, t);
        t = gsm_add(t, temp3);
        erp[(mc & 3) + 3 * i] = gsm_asr(t, temp2);
    }
}

/* ---- Long-term synthesis filter (ETSI GSM 06.10 §4.3.2) ------------------ */

static void ltp_synthesis_subframe(EmberGsmState* st, int16_t nc, int16_t bc, const int16_t erp[40], int16_t* drp) {
    static const int16_t k_qlb[4] = { 3277, 11469, 21299, 32767 };
    int16_t nr = (nc < 40 || nc > 120) ? st->nrp : nc;
    st->nrp = nr;

    int16_t brp = k_qlb[bc & 3];
    for (int k = 0; k < 40; k++) {
        int16_t drpp = gsm_mult_r(brp, drp[k - nr]);
        drp[k] = gsm_add(erp[k], drpp);
    }
}

/* ---- Short-term synthesis filter (ETSI GSM 06.10 §4.3.3) ----------------- */

static void decode_lar(const int16_t larc[8], int16_t larpp[8]) {
    static const int16_t k_mic[8] = { -32, -32, -16, -16, -8, -8, -4, -4 };
    static const int16_t k_b[8] = { 0, 0, 2048, -2560, 94, -1792, -341, -1144 };
    static const int16_t k_inva[8] = { 13107, 13107, 13107, 13107, 19223, 17476, 31454, 29708 };

    for (int i = 0; i < 8; i++) {
        int16_t t1 = gsm_asl(gsm_add(larc[i], k_mic[i]), 10);
        int16_t t2 = gsm_asl(k_b[i], 1);
        t1 = gsm_sub(t1, t2);
        t1 = gsm_mult_r(k_inva[i], t1);
        larpp[i] = gsm_add(t1, t1);
    }
}

static void interp_lar_segment(int seg, const int16_t prev[8], const int16_t curr[8], int16_t out[8]) {
    for (int i = 0; i < 8; i++) {
        if (seg == 0) {
            out[i] = gsm_add(gsm_add(gsm_asr(prev[i], 2), gsm_asr(curr[i], 2)), gsm_asr(prev[i], 1));
        } else if (seg == 1) {
            out[i] = gsm_add(gsm_asr(prev[i], 1), gsm_asr(curr[i], 1));
        } else if (seg == 2) {
            out[i] = gsm_add(gsm_add(gsm_asr(prev[i], 2), gsm_asr(curr[i], 2)), gsm_asr(curr[i], 1));
        } else {
            out[i] = curr[i];
        }
    }
}

static void lar_to_rp(const int16_t larp[8], int16_t rp[8]) {
    for (int i = 0; i < 8; i++) {
        int16_t t = gsm_abs(larp[i]);
        if (t < 11059) {
            t = gsm_asl(t, 1);
        } else if (t < 20070) {
            t = gsm_add(t, 11059);
        } else {
            t = gsm_add(gsm_asr(t, 2), 26112);
        }
        rp[i] = larp[i] < 0 ? (int16_t)(-t) : t;
    }
}

static void short_term_synth_segment(int16_t v[9], const int16_t rp[8], int count, const int16_t* wt, int16_t* sr) {
    for (int k = 0; k < count; k++) {
        int16_t sri = wt[k];
        for (int i = 7; i >= 0; i--) {
            int16_t rrp = rp[i];
            int16_t tmp = gsm_mult_r(rrp, v[i]);
            sri = gsm_sub(sri, tmp);
            tmp = gsm_mult_r(rrp, sri);
            v[i + 1] = gsm_add(v[i], tmp);
        }
        v[0] = sri;
        sr[k] = sri;
    }
}

static void short_term_synthesis(EmberGsmState* st, const int16_t larc[8], const int16_t wt[160], int16_t sr[160]) {
    static const int k_seg_len[4] = { 13, 14, 13, 120 };
    int16_t* curr = st->lar_pp[st->j];
    int16_t* prev = st->lar_pp[st->j ^ 1];
    st->j ^= 1;

    decode_lar(larc, curr);

    int pos = 0;
    for (int seg = 0; seg < 4; seg++) {
        int16_t larp[8];
        int16_t rp[8];
        interp_lar_segment(seg, prev, curr, larp);
        lar_to_rp(larp, rp);
        short_term_synth_segment(st->v, rp, k_seg_len[seg], wt + pos, sr + pos);
        pos += k_seg_len[seg];
    }
}

/* ---- Postprocessing (ETSI GSM 06.10 §4.3.4–4.3.5) ------------------------ */

static void postprocess_frame(EmberGsmState* st, const int16_t sr[160], int16_t out[160]) {
    int16_t msr = st->msr;
    for (int k = 0; k < 160; k++) {
        int16_t tmp = gsm_add(sr[k], gsm_mult_r(msr, 28180));
        msr = tmp;
        uint16_t doubled = (uint16_t)gsm_add(tmp, tmp);
        out[k] = (int16_t)(doubled & 0xFFF8u);
    }
    st->msr = msr;
}

/* ---- Single 260-bit frame decode ----------------------------------------- */

static void decode_frame(EmberGsmState* st, const GsmFrameParams* p, int16_t out[EMBER_GSM_FRAME_SAMPLES]) {
    for (int sf = 0; sf < 4; sf++) {
        int16_t erp[40];
        rpe_decode_subframe(p->xmaxc[sf], p->mc[sf], p->xmc[sf], erp);
        ltp_synthesis_subframe(st, p->nc[sf], p->bc[sf], erp, st->dp0 + 120 + sf * 40);
    }

    int16_t sr[EMBER_GSM_FRAME_SAMPLES];
    short_term_synthesis(st, p->larc, st->dp0 + 120, sr);
    memmove(st->dp0, st->dp0 + EMBER_GSM_FRAME_SAMPLES, 120 * sizeof(int16_t));
    postprocess_frame(st, sr, out);
}

/* ---- Public API ---------------------------------------------------------- */

void ember_gsm_init(EmberGsmState* st) {
    if (!st) {
        return;
    }
    memset(st, 0, sizeof(*st));
    st->nrp = 40;
}

void ember_gsm_decode_block(EmberGsmState* st, const uint8_t src[EMBER_GSM_BLOCK_BYTES],
                            int16_t dst[EMBER_GSM_BLOCK_SAMPLES]) {
    GsmFrameParams p0;
    GsmFrameParams p1;
    unpack_wav49_frame(src, 0u, &p0);
    unpack_wav49_frame(src, 260u, &p1);
    decode_frame(st, &p0, dst);
    decode_frame(st, &p1, dst + EMBER_GSM_FRAME_SAMPLES);
}

static int span_in_bounds(uint64_t mem_size, uint32_t va, uint64_t len) {
    return (uint64_t)va <= mem_size && len <= mem_size - (uint64_t)va;
}

static void store_samples_le(uint8_t* dst, const int16_t* samples, uint32_t count) {
    for (uint32_t i = 0; i < count; i++) {
        uint16_t u = (uint16_t)samples[i];
        dst[i * 2u] = (uint8_t)(u & 0xFFu);
        dst[i * 2u + 1u] = (uint8_t)((u >> 8) & 0xFFu);
    }
}

static int validate_guest_req(const EmberGsmGuestReq* req) {
    if (!req || !req->mem) {
        return -1;
    }
    if (req->src_bytes < 0 || req->dst_samples < 0) {
        return -1;
    }
    uint64_t sb = (uint64_t)(uint32_t)req->src_bytes;
    uint64_t db = (uint64_t)(uint32_t)req->dst_samples * 2ull;
    if (!span_in_bounds(req->mem_size, req->src_va, sb)) {
        return -1;
    }
    if (!span_in_bounds(req->mem_size, req->dst_va, db)) {
        return -1;
    }
    return (sb % EMBER_GSM_BLOCK_BYTES) == 0u ? 0 : -1;
}

static uint32_t decode_guest_blocks(const EmberGsmGuestReq* req, uint32_t nblocks) {
    EmberGsmState st;
    ember_gsm_init(&st);

    uint32_t written = 0;
    uint32_t cap = (uint32_t)req->dst_samples;
    for (uint32_t b = 0; b < nblocks && written < cap; b++) {
        uint8_t blk[EMBER_GSM_BLOCK_BYTES];
        int16_t pcm[EMBER_GSM_BLOCK_SAMPLES];
        memcpy(blk, req->mem + (uint64_t)req->src_va + (uint64_t)b * EMBER_GSM_BLOCK_BYTES, EMBER_GSM_BLOCK_BYTES);
        ember_gsm_decode_block(&st, blk, pcm);
        uint32_t rem = cap - written;
        uint32_t take = rem < EMBER_GSM_BLOCK_SAMPLES ? rem : EMBER_GSM_BLOCK_SAMPLES;
        store_samples_le(req->mem + (uint64_t)req->dst_va + (uint64_t)written * 2ull, pcm, take);
        written += take;
    }
    return written;
}

int ember_gsm_decode_guest(const EmberGsmGuestReq* req, int32_t* out_decoded) {
    if (!out_decoded || validate_guest_req(req) != 0) {
        return -1;
    }
    uint32_t nblocks = (uint32_t)req->src_bytes / EMBER_GSM_BLOCK_BYTES;
    if (nblocks == 0u || req->dst_samples == 0) {
        *out_decoded = 0;
        return 0;
    }
    *out_decoded = (int32_t)decode_guest_blocks(req, nblocks);
    return 0;
}
