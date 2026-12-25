// Hybrid central likelihood: two additions to the production MF-WSEQP engine, compiled into a
// private .so (the production source is #included unchanged; nothing in dynamite-prod is modified).
//  - mf_truncate_asym_rows: drop appended asym rows >= n_keep, so each Newton iteration can replace its
//    per-star block without reloading the orbit library.
//  - load_pm_csr_subset: exact_ll_solver.c::load_pm_csr, but apertures with ap_offset < 0 are parsed
//    and skipped, so only the central apertures' orbit histograms are kept in memory.
#include MF_NNLS_SRC

extern "C" {

int64_t mf_asym_rows(void* handle) { return static_cast<CompactProblem*>(handle)->asym_csc.n_rows; }

int mf_truncate_asym_rows(void* handle, int64_t n_keep) {
    auto* prob = static_cast<CompactProblem*>(handle);
    CompactCSC& csc = prob->asym_csc;
    if (n_keep < 0 || n_keep > csc.n_rows) return -1;
    if (n_keep == csc.n_rows) return 0;
    const int64_t n_cols = static_cast<int64_t>(csc.col_ptr.size()) - 1;
    std::vector<uint64_t> new_ptr(static_cast<size_t>(n_cols) + 1, 0);
    // rows are ascending within each column (appends add higher rows), so the kept rows are a prefix
    for (int64_t c = 0; c < n_cols; ++c) {
        uint64_t p0 = csc.col_ptr[c], p1 = csc.col_ptr[c + 1];
        const int32_t* it = std::lower_bound(csc.row_idx.data() + p0, csc.row_idx.data() + p1, static_cast<int32_t>(n_keep));
        new_ptr[c + 1] = new_ptr[c] + static_cast<uint64_t>(it - (csc.row_idx.data() + p0));
    }
    std::vector<int32_t> ri(new_ptr[n_cols]);
    std::vector<double> vv(new_ptr[n_cols]);
#pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < n_cols; ++c) {
        uint64_t len = new_ptr[c + 1] - new_ptr[c];
        if (len) {
            std::memcpy(ri.data() + new_ptr[c], csc.row_idx.data() + csc.col_ptr[c], len * sizeof(int32_t));
            std::memcpy(vv.data() + new_ptr[c], csc.vals.data() + csc.col_ptr[c], len * sizeof(double));
        }
    }
    csc.col_ptr = std::move(new_ptr);
    csc.row_idx = std::move(ri);
    csc.vals = std::move(vv);
    csc.n_rows = n_keep;
    csc.b.resize(static_cast<size_t>(n_keep));
    csc.is_mass.resize(static_cast<size_t>(n_keep));
    prob->ws_nthreads = 0;  // force SpMV workspace re-allocation
    return 0;
}

// Orbit-major CSR of the kept apertures' 2D PM histograms (cells indexed into the caller's compact layout).
int load_pm_csr_subset(const char* cmd, int64_t norb, int64_t n_ap, const int32_t* ap_nv0, const int32_t* ap_nv1,
                       const int64_t* ap_offset, int64_t* indptr_out, int64_t cap, int32_t* col_out, float* val_out,
                       int64_t* nnz_out) {
    FILE* fp = popen(cmd, "r");
    if (!fp) return -1;
    std::vector<char> iobuf(8u << 20);
    setvbuf(fp, iobuf.data(), _IOFBF, iobuf.size());
    std::vector<uint8_t> buf(1 << 16);
    int64_t nnz = 0;
    int rc = 0;
    for (int64_t orb = 0; orb < norb && rc == 0; ++orb) {
        indptr_out[orb] = nnz;
        for (int64_t a = 0; a < n_ap; ++a) {
            int32_t hdr[6];
            if (fread(hdr, sizeof(int32_t), 6, fp) != 6 || hdr[0] != 16 || hdr[5] != 16) { rc = -2; break; }
            const int32_t i0 = hdr[1], j0 = hdr[2], i1 = hdr[3], j1 = hdr[4];
            if (i0 > i1 || j0 > j1) continue;
            int32_t nb = 0;
            if (fread(&nb, sizeof(int32_t), 1, fp) != 1) { rc = -3; break; }
            const int64_t len0 = i1 - i0 + 1, len1 = j1 - j0 + 1, cnt = len0 * len1;
            if (nb != cnt * 4 && nb != cnt * 8) { rc = -4; break; }
            if (buf.size() < static_cast<size_t>(nb) + 4) buf.resize(static_cast<size_t>(nb) * 2 + 4);
            if (fread(buf.data(), 1, static_cast<size_t>(nb) + 4, fp) != static_cast<size_t>(nb) + 4) { rc = -5; break; }
            const int64_t base = ap_offset[a];
            if (base < 0) continue;  // not a central aperture
            const int32_t nv1 = ap_nv1[a], c0 = (ap_nv0[a] - 1) / 2, c1 = (nv1 - 1) / 2;
            for (int64_t jj = 0; jj < len1; ++jj) {
                for (int64_t ii = 0; ii < len0; ++ii) {
                    const int64_t k = jj * len0 + ii;
                    const float v = (nb == cnt * 4) ? reinterpret_cast<const float*>(buf.data())[k]
                                                    : static_cast<float>(reinterpret_cast<const double*>(buf.data())[k]);
                    if (v == 0.0f) continue;
                    if (nnz >= cap) { rc = -6; break; }
                    col_out[nnz] = static_cast<int32_t>(base + static_cast<int64_t>(i0 + ii + c0) * nv1 + (j0 + jj + c1));
                    val_out[nnz++] = v;
                }
            }
        }
    }
    indptr_out[norb] = nnz;
    *nnz_out = nnz;
    int st = pclose(fp);
    return rc != 0 ? rc : (st != 0 ? -7 : 0);
}

}  // extern "C"
