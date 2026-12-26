// ember_eir2_wire_hdr.c — EIR v2 packed wire v7 header validation, layout
// calculation, SOA uleb128 function table decoding, and 4-frame zstd splits.
//
// Pure C, zero LLVM dependencies.

#include "ember_eir2_wire_internal.h"

static void wire_stream_sizes(const Eir2WireHeader* wh, uint32_t sz[WS_COUNT]) {
    const uint32_t v[WS_COUNT] = { wh->ops_size,     wh->int_regs_size, wh->vec_regs_size, wh->disp_size,
                                   wh->int_imm_size, wh->br_delta_size, wh->cidx_size,     wh->other_imm_size };
    memcpy(sz, v, sizeof(v));
}

static int compute_wire_layout(const Eir2WireHeader* wh, size_t v7_size, WireLayout* L) {
    uint32_t ssz[WS_COUNT];
    uint64_t off = sizeof(Eir2WireHeader);
    off += (uint64_t)wh->v128_count * 16u + (uint64_t)wh->f64_count * 8u + (uint64_t)wh->f32_count * 4u;
    L->sig_tab_off = (size_t)off;
    off += (uint64_t)wh->sig_count * sizeof(Eir2SigEntry);
    L->sig_types_off = (size_t)off;
    off += (uint64_t)wh->sig_types_size;
    off += (uint64_t)wh->icall_table_count * sizeof(Eir2IcallTableEntry)
           + (uint64_t)wh->icall_entry_count * sizeof(uint32_t);
    L->prefix_len = (size_t)(off - sizeof(Eir2WireHeader));
    L->ftab_off = (size_t)off;
    off += (uint64_t)wh->ftab_size;
    wire_stream_sizes(wh, ssz);
    for (unsigned s = 0; s < WS_COUNT; s++) {
        L->stream_off[s] = (size_t)off;
        off += (uint64_t)ssz[s];
    }
    return off == (uint64_t)v7_size ? 0 : -1;
}

static int has_valid_wire_magic(const Eir2WireHeader* wh) {
    return wh->magic[0] == EIR2_MAGIC0 && wh->magic[1] == EIR2_MAGIC1 && wh->magic[2] == EIR2_MAGIC2
           && wh->magic[3] == EIR2_MAGIC3 && wh->version == EIR2_VERSION_PACKED;
}

static int validate_wire_counts(const Eir2WireHeader* wh, char* err, size_t errlen) {
    if (wh->func_count == 0 || wh->func_count > EIR2_MAX_FUNCS || wh->entry_func >= wh->func_count) {
        return eir2_wire_fail(err, errlen, "wire v7: invalid func_count or entry_func");
    }
    if (wh->sig_count == 0 || wh->sig_count > EIR2_MAX_SIGS) {
        return eir2_wire_fail(err, errlen, "wire v7: invalid sig_count");
    }
    if (wh->icall_table_count > EIR2_MAX_ICALL_TABLES || wh->icall_entry_count > EIR2_MAX_ICALL_ENTRIES) {
        return eir2_wire_fail(err, errlen, "wire v7: table counts exceed limits");
    }
    return 0;
}

int eir2_wire_validate_header(const uint8_t* v7_pay, size_t v7_size, Eir2WireHeader* wh, WireLayout* L, char* err,
                              size_t errlen) {
    if (!v7_pay || v7_size < sizeof(*wh)) {
        return eir2_wire_fail(err, errlen, "wire v7: payload too small for header");
    }
    if ((uint64_t)v7_size > EIR2_MAX_PAYLOAD_SIZE) {
        return eir2_wire_fail(err, errlen, "wire v7: payload exceeds maximum size");
    }
    memcpy(wh, v7_pay, sizeof(*wh));
    if (!has_valid_wire_magic(wh)) {
        return eir2_wire_fail(err, errlen, "wire v7: bad magic or version");
    }
    if (wh->reserved != 0 || (wh->flags & ~EIR2_WIRE_FLAGS_KNOWN) != 0) {
        return eir2_wire_fail(err, errlen, "wire v7: non-zero reserved bits or unknown flags");
    }
    if (validate_wire_counts(wh, err, errlen) != 0) {
        return -1;
    }
    if (compute_wire_layout(wh, v7_size, L) != 0) {
        return eir2_wire_fail(err, errlen, "wire v7: payload size does not match header layout");
    }
    return 0;
}

int eir2_wire_frame_splits(const uint8_t* v7_pay, size_t v7_size, size_t splits[3]) {
    Eir2WireHeader wh;
    WireLayout L;
    if (!splits || eir2_wire_validate_header(v7_pay, v7_size, &wh, &L, NULL, 0) != 0) {
        return -1;
    }
    splits[0] = L.stream_off[WS_IREGS];
    splits[1] = L.stream_off[WS_VREGS];
    splits[2] = L.stream_off[WS_DISP];
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_wire_validate_sigs(const Eir2WireHeader* wh, const uint8_t* sig_tab, char* err, size_t errlen) {
    for (uint32_t i = 0; i < wh->sig_count; i++) {
        Eir2SigEntry se;
        memcpy(&se, sig_tab + (size_t)i * sizeof(se), sizeof(se));
        if (se.param_count > EIR2_MAX_PARAMS || se.ret_count > EIR2_MAX_RETURNS) {
            return eir2_wire_fail(err, errlen, "wire v7: signature arity exceeds limits");
        }
        uint64_t end = (uint64_t)se.types_off + (uint64_t)se.param_count + (uint64_t)se.ret_count;
        if (end > (uint64_t)wh->sig_types_size) {
            return eir2_wire_fail(err, errlen, "wire v7: signature types out of bounds");
        }
    }
    return 0;
}

static int read_ftab_u32_col(Eir2Cur* cf, uint32_t n, uint32_t min_v, uint32_t max_v, uint32_t* dst) {
    for (uint32_t i = 0; i < n; i++) {
        uint64_t v = eir2_cur_uleb(cf);
        if (cf->overrun || v < min_v || v > max_v) {
            return -1;
        }
        dst[i] = (uint32_t)v;
    }
    return 0;
}

static void assign_ftab_meta_col(UnpackFuncMeta* meta, uint32_t n, unsigned c, const uint32_t* tmp) {
    for (uint32_t i = 0; i < n; i++) {
        uint32_t v = tmp[i];
        switch (c) {
            case 0:
                meta[i].sig_idx = v;
                break;
            case 1:
                meta[i].bb_count = v;
                break;
            case 2:
                meta[i].int_slots = (uint16_t)v;
                break;
            default:
                meta[i].vec_slots = (uint16_t)v;
                break;
        }
    }
}

static int decode_ftab_meta_cols(Eir2Cur* cf, const Eir2WireHeader* wh, UnpackFuncMeta* meta, char* err,
                                 size_t errlen) {
    uint32_t n = wh->func_count;
    const uint32_t mins[4] = { 0u, 1u, 0u, 0u };
    const uint32_t maxs[4] = { wh->sig_count - 1u, EIR2_MAX_BBS, EIR2_MAX_SLOTS, EIR2_MAX_SLOTS };
    uint32_t* tmp = (uint32_t*)malloc((size_t)n * sizeof(uint32_t));
    if (!tmp) {
        return eir2_wire_fail(err, errlen, "wire v7: out of memory");
    }
    for (unsigned c = 0; c < 4u; c++) {
        if (read_ftab_u32_col(cf, n, mins[c], maxs[c], tmp) != 0) {
            free(tmp);
            return eir2_wire_fail(err, errlen, "wire v7: ftab metadata column out of range");
        }
        assign_ftab_meta_col(meta, n, c, tmp);
    }
    free(tmp);
    return 0;
}

static int decode_ftab_stream_col(Eir2Cur* cf, uint32_t n, unsigned s, uint32_t total, UnpackFuncMeta* meta) {
    uint64_t acc = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t v = eir2_cur_uleb(cf);
        if (cf->overrun || v > total || acc + v > total) {
            return -1;
        }
        meta[i].off[s] = (uint32_t)acc;
        meta[i].len[s] = (uint32_t)v;
        acc += v;
    }
    return acc == total ? 0 : -1;
}

int eir2_wire_decode_soa_ftab(const Eir2WireHeader* wh, const uint8_t* ftab_ptr, UnpackFuncMeta* meta, char* err,
                              size_t errlen) {
    Eir2Cur cf;
    uint32_t ssz[WS_COUNT];
    eir2_cur_init(&cf, ftab_ptr, 0, wh->ftab_size);
    if (decode_ftab_meta_cols(&cf, wh, meta, err, errlen) != 0) {
        return -1;
    }
    wire_stream_sizes(wh, ssz);
    for (unsigned s = 0; s < WS_COUNT; s++) {
        if (decode_ftab_stream_col(&cf, wh->func_count, s, ssz[s], meta) != 0) {
            return eir2_wire_fail(err, errlen, "wire v7: ftab stream lengths invalid");
        }
    }
    if (!eir2_cur_at_end(&cf) || cf.overrun) {
        return eir2_wire_fail(err, errlen, "wire v7: trailing bytes in SOA ftab");
    }
    return 0;
}
