// ember_eir_wire_hdr.c — EIR packed wire v7 header validation, layout
// calculation, SOA uleb128 function table decoding, and 4-frame zstd splits.
//
// Pure C, zero LLVM dependencies.

#include "ember_eir_wire_internal.h"

static void wire_stream_sizes(const EirWireHeader* wh, uint32_t sz[WS_COUNT]) {
    const uint32_t v[WS_COUNT] = { wh->ops_size,     wh->int_regs_size, wh->vec_regs_size, wh->disp_size,
                                   wh->int_imm_size, wh->br_delta_size, wh->cidx_size,     wh->other_imm_size };
    memcpy(sz, v, sizeof(v));
}

static int compute_wire_layout(const EirWireHeader* wh, size_t v7_size, WireLayout* L) {
    uint32_t ssz[WS_COUNT];
    uint64_t off = sizeof(EirWireHeader);
    off += (uint64_t)wh->v128_count * 16u + (uint64_t)wh->f64_count * 8u + (uint64_t)wh->f32_count * 4u;
    L->sig_tab_off = (size_t)off;
    off += (uint64_t)wh->sig_count * sizeof(EirSigEntry);
    L->sig_types_off = (size_t)off;
    off += (uint64_t)wh->sig_types_size;
    off += (uint64_t)wh->icall_table_count * sizeof(EirIcallTableEntry)
           + (uint64_t)wh->icall_entry_count * sizeof(uint32_t);
    L->prefix_len = (size_t)(off - sizeof(EirWireHeader));
    L->ftab_off = (size_t)off;
    off += (uint64_t)wh->ftab_size;
    wire_stream_sizes(wh, ssz);
    for (unsigned s = 0; s < WS_COUNT; s++) {
        L->stream_off[s] = (size_t)off;
        off += (uint64_t)ssz[s];
    }
    return off == (uint64_t)v7_size ? 0 : -1;
}

static int has_valid_wire_magic(const EirWireHeader* wh) {
    return wh->magic[0] == EIR_MAGIC0 && wh->magic[1] == EIR_MAGIC1 && wh->magic[2] == EIR_MAGIC2
           && wh->magic[3] == EIR_MAGIC3 && wh->version == EIR_VERSION_PACKED;
}

static int validate_wire_counts(const EirWireHeader* wh, char* err, size_t errlen) {
    if (wh->func_count == 0 || wh->func_count > EIR_MAX_FUNCS || wh->entry_func >= wh->func_count) {
        return eir_wire_fail(err, errlen, "wire v7: invalid func_count or entry_func");
    }
    if (wh->sig_count == 0 || wh->sig_count > EIR_MAX_SIGS) {
        return eir_wire_fail(err, errlen, "wire v7: invalid sig_count");
    }
    if (wh->icall_table_count > EIR_MAX_ICALL_TABLES || wh->icall_entry_count > EIR_MAX_ICALL_ENTRIES) {
        return eir_wire_fail(err, errlen, "wire v7: table counts exceed limits");
    }
    return 0;
}

int eir_wire_validate_header(const uint8_t* v7_pay, size_t v7_size, EirWireHeader* wh, WireLayout* L, char* err,
                              size_t errlen) {
    if (!v7_pay || v7_size < sizeof(*wh)) {
        return eir_wire_fail(err, errlen, "wire v7: payload too small for header");
    }
    if ((uint64_t)v7_size > EIR_MAX_PAYLOAD_SIZE) {
        return eir_wire_fail(err, errlen, "wire v7: payload exceeds maximum size");
    }
    memcpy(wh, v7_pay, sizeof(*wh));
    if (!has_valid_wire_magic(wh)) {
        return eir_wire_fail(err, errlen, "wire v7: bad magic or version");
    }
    if (wh->reserved != 0 || (wh->flags & ~EIR_WIRE_FLAGS_KNOWN) != 0) {
        return eir_wire_fail(err, errlen, "wire v7: non-zero reserved bits or unknown flags");
    }
    if (validate_wire_counts(wh, err, errlen) != 0) {
        return -1;
    }
    if (compute_wire_layout(wh, v7_size, L) != 0) {
        return eir_wire_fail(err, errlen, "wire v7: payload size does not match header layout");
    }
    return 0;
}

int eir_wire_frame_splits(const uint8_t* v7_pay, size_t v7_size, size_t splits[3]) {
    EirWireHeader wh;
    WireLayout L;
    if (!splits || eir_wire_validate_header(v7_pay, v7_size, &wh, &L, NULL, 0) != 0) {
        return -1;
    }
    splits[0] = L.stream_off[WS_IREGS];
    splits[1] = L.stream_off[WS_VREGS];
    splits[2] = L.stream_off[WS_DISP];
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir_wire_validate_sigs(const EirWireHeader* wh, const uint8_t* sig_tab, char* err, size_t errlen) {
    for (uint32_t i = 0; i < wh->sig_count; i++) {
        EirSigEntry se;
        memcpy(&se, sig_tab + (size_t)i * sizeof(se), sizeof(se));
        if (se.param_count > EIR_MAX_PARAMS || se.ret_count > EIR_MAX_RETURNS) {
            return eir_wire_fail(err, errlen, "wire v7: signature arity exceeds limits");
        }
        uint64_t end = (uint64_t)se.types_off + (uint64_t)se.param_count + (uint64_t)se.ret_count;
        if (end > (uint64_t)wh->sig_types_size) {
            return eir_wire_fail(err, errlen, "wire v7: signature types out of bounds");
        }
    }
    return 0;
}

static int read_ftab_u32_col(EirCur* cf, uint32_t n, uint32_t min_v, uint32_t max_v, uint32_t* dst) {
    for (uint32_t i = 0; i < n; i++) {
        uint64_t v = eir_cur_uleb(cf);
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

static int decode_ftab_meta_cols(EirCur* cf, const EirWireHeader* wh, UnpackFuncMeta* meta, char* err,
                                 size_t errlen) {
    uint32_t n = wh->func_count;
    const uint32_t mins[4] = { 0u, 1u, 0u, 0u };
    const uint32_t maxs[4] = { wh->sig_count - 1u, EIR_MAX_BBS, EIR_MAX_SLOTS, EIR_MAX_SLOTS };
    uint32_t* tmp = (uint32_t*)malloc((size_t)n * sizeof(uint32_t));
    if (!tmp) {
        return eir_wire_fail(err, errlen, "wire v7: out of memory");
    }
    for (unsigned c = 0; c < 4u; c++) {
        if (read_ftab_u32_col(cf, n, mins[c], maxs[c], tmp) != 0) {
            free(tmp);
            return eir_wire_fail(err, errlen, "wire v7: ftab metadata column out of range");
        }
        assign_ftab_meta_col(meta, n, c, tmp);
    }
    free(tmp);
    return 0;
}

static int decode_ftab_stream_col(EirCur* cf, uint32_t n, unsigned s, uint32_t total, UnpackFuncMeta* meta) {
    uint64_t acc = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t v = eir_cur_uleb(cf);
        if (cf->overrun || v > total || acc + v > total) {
            return -1;
        }
        meta[i].off[s] = (uint32_t)acc;
        meta[i].len[s] = (uint32_t)v;
        acc += v;
    }
    return acc == total ? 0 : -1;
}

int eir_wire_decode_soa_ftab(const EirWireHeader* wh, const uint8_t* ftab_ptr, UnpackFuncMeta* meta, char* err,
                              size_t errlen) {
    EirCur cf;
    uint32_t ssz[WS_COUNT];
    eir_cur_init(&cf, ftab_ptr, 0, wh->ftab_size);
    if (decode_ftab_meta_cols(&cf, wh, meta, err, errlen) != 0) {
        return -1;
    }
    wire_stream_sizes(wh, ssz);
    for (unsigned s = 0; s < WS_COUNT; s++) {
        if (decode_ftab_stream_col(&cf, wh->func_count, s, ssz[s], meta) != 0) {
            return eir_wire_fail(err, errlen, "wire v7: ftab stream lengths invalid");
        }
    }
    if (!eir_cur_at_end(&cf) || cf.overrun) {
        return eir_wire_fail(err, errlen, "wire v7: trailing bytes in SOA ftab");
    }
    return 0;
}
