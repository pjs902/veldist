#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int64_t norb;
    int64_t total_cells;
    int64_t nnz;
    int64_t *indptr;
    int32_t *col;
    float *val;
} OrbitCSR;

void free_orbit_csr(OrbitCSR *csr) {
    if (!csr) return;
    free(csr->indptr);
    free(csr->col);
    free(csr->val);
    free(csr);
}

int64_t get_csr_nnz(const OrbitCSR *csr) {
    return csr ? csr->nnz : -1;
}

/*
 * Load a DYNAMITE 2D PM orbit histogram file directly from a popen()
 * decompression pipe (e.g. `lbzip2 -dc -n 4 file.bz2`) into an orbit-major CSR
 * float32 sparse matrix.
 */
OrbitCSR *load_pm_csr(
    const char *cmd,
    int64_t norb,
    int64_t n_ap,
    const int32_t *ap_nv0,
    const int32_t *ap_nv1,
    const int64_t *ap_offset,
    int64_t total_cells)
{
    FILE *fp = popen(cmd, "r");
    if (!fp) return NULL;

    static const size_t IOBUF_SZ = 8 * 1024 * 1024;
    char *iobuf = (char *)malloc(IOBUF_SZ);
    if (iobuf) {
        setvbuf(fp, iobuf, _IOFBF, IOBUF_SZ);
    }

    OrbitCSR *csr = (OrbitCSR *)calloc(1, sizeof(OrbitCSR));
    if (!csr) {
        pclose(fp);
        free(iobuf);
        return NULL;
    }
    csr->norb = norb;
    csr->total_cells = total_cells;
    csr->indptr = (int64_t *)malloc((size_t)(norb + 1) * sizeof(int64_t));
    if (!csr->indptr) {
        pclose(fp);
        free(iobuf);
        free(csr);
        return NULL;
    }

    int64_t cap = (int64_t)1 << 24; /* 16M entries initial (~128 MB) */
    int32_t *col = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    float *val = (float *)malloc((size_t)cap * sizeof(float));
    if (!col || !val) {
        free(col);
        free(val);
        free(csr->indptr);
        free(csr);
        pclose(fp);
        free(iobuf);
        return NULL;
    }

    size_t val_cap = 4096 * 8;
    uint8_t *val_buf = (uint8_t *)malloc(val_cap);
    if (!val_buf) {
        free(col);
        free(val);
        free(csr->indptr);
        free(csr);
        pclose(fp);
        free(iobuf);
        return NULL;
    }

    int64_t nnz = 0;
    int32_t hdr[6];
    int ok = 1;

    for (int64_t orb = 0; orb < norb; orb++) {
        csr->indptr[orb] = nnz;
        for (int64_t a = 0; a < n_ap; a++) {
            if (fread(hdr, sizeof(int32_t), 6, fp) != 6) {
                ok = 0;
                goto done;
            }
            if (hdr[0] != 16 || hdr[5] != 16) {
                ok = 0;
                goto done;
            }
            const int32_t imin0 = hdr[1];
            const int32_t imin1 = hdr[2];
            const int32_t imax0 = hdr[3];
            const int32_t imax1 = hdr[4];
            if (imin0 <= imax0 && imin1 <= imax1) {
                int32_t nb = 0;
                if (fread(&nb, sizeof(int32_t), 1, fp) != 1) {
                    ok = 0;
                    goto done;
                }
                const int64_t len0 = (int64_t)(imax0 - imin0 + 1);
                const int64_t len1 = (int64_t)(imax1 - imin1 + 1);
                const int64_t cnt = len0 * len1;
                if (nb < 0 || (nb != cnt * 4 && nb != cnt * 8)) {
                    ok = 0;
                    goto done;
                }
                size_t need = (size_t)nb + sizeof(int32_t);
                if (need > val_cap) {
                    val_cap = need * 2;
                    uint8_t *nbuf = (uint8_t *)realloc(val_buf, val_cap);
                    if (!nbuf) {
                        ok = 0;
                        goto done;
                    }
                    val_buf = nbuf;
                }
                if (fread(val_buf, 1, need, fp) != need) {
                    ok = 0;
                    goto done;
                }
                int32_t trail = 0;
                memcpy(&trail, val_buf + nb, sizeof(int32_t));
                if (trail != nb) {
                    ok = 0;
                    goto done;
                }

                if (nnz + cnt > cap) {
                    while (nnz + cnt > cap) cap = (cap * 3) / 2;
                    int32_t *ncol = (int32_t *)realloc(col, (size_t)cap * sizeof(int32_t));
                    float *nval = (float *)realloc(val, (size_t)cap * sizeof(float));
                    if (!ncol || !nval) {
                        if (ncol) col = ncol;
                        if (nval) val = nval;
                        ok = 0;
                        goto done;
                    }
                    col = ncol;
                    val = nval;
                }

                const int32_t nv0 = ap_nv0[a];
                const int32_t nv1 = ap_nv1[a];
                const int32_t c0 = (nv0 - 1) / 2;
                const int32_t c1 = (nv1 - 1) / 2;
                const int64_t base = ap_offset[a];
                const int is_f32 = (nb == cnt * 4);

                if (is_f32) {
                    const float *vf = (const float *)val_buf;
                    for (int64_t j1 = 0; j1 < len1; j1++) {
                        const int32_t b1 = imin1 + (int32_t)j1 + c1;
                        const float *cptr = vf + j1 * len0;
                        for (int64_t j0 = 0; j0 < len0; j0++) {
                            const float v = cptr[j0];
                            if (v != 0.0f) {
                                const int32_t b0 = imin0 + (int32_t)j0 + c0;
                                col[nnz] = (int32_t)(base + (int64_t)b0 * nv1 + b1);
                                val[nnz] = v;
                                nnz++;
                            }
                        }
                    }
                } else {
                    const double *vd = (const double *)val_buf;
                    for (int64_t j1 = 0; j1 < len1; j1++) {
                        const int32_t b1 = imin1 + (int32_t)j1 + c1;
                        const double *cptr = vd + j1 * len0;
                        for (int64_t j0 = 0; j0 < len0; j0++) {
                            const float v = (float)cptr[j0];
                            if (v != 0.0f) {
                                const int32_t b0 = imin0 + (int32_t)j0 + c0;
                                col[nnz] = (int32_t)(base + (int64_t)b0 * nv1 + b1);
                                val[nnz] = v;
                                nnz++;
                            }
                        }
                    }
                }
            }
        }
    }
    csr->indptr[norb] = nnz;

done:
    free(val_buf);
    int st = pclose(fp);
    free(iobuf);
    if (!ok || st != 0) {
        free(col);
        free(val);
        free(csr->indptr);
        free(csr);
        return NULL;
    }
    /* Shrink to exact fit */
    if (nnz > 0) {
        int32_t *ncol = (int32_t *)realloc(col, (size_t)nnz * sizeof(int32_t));
        float *nval = (float *)realloc(val, (size_t)nnz * sizeof(float));
        if (ncol) col = ncol;
        if (nval) val = nval;
    }
    csr->col = col;
    csr->val = val;
    csr->nnz = nnz;
    return csr;
}

/*
 * Forward PM contraction: out_pm = H_pm @ w (exact float64 accumulation).
 * w layout: [tube_0_pos, tube_0_neg, ..., tube_{nt-1}_neg, box_0, ..., box_{nb-1}]
 */
int pm_forward(
    const OrbitCSR *tube,
    const OrbitCSR *box,
    const int32_t *mirror_idx,
    const double *w,
    double *out_pm,
    int n_threads)
{
    if (!tube || !box) return -1;
    const int64_t total_cells = tube->total_cells;
    const int64_t nt = tube->norb;
    const int64_t nb = box->norb;
    if (n_threads < 1) n_threads = 1;

    double *tbuf = (double *)calloc((size_t)n_threads * (size_t)total_cells, sizeof(double));
    if (!tbuf) return -2;

    const int64_t *t_ptr = tube->indptr;
    const int32_t *t_col = tube->col;
    const float *t_val = tube->val;
    const int64_t *b_ptr = box->indptr;
    const int32_t *b_col = box->col;
    const float *b_val = box->val;
    const double *w_box = w + 2 * nt;

    #pragma omp parallel num_threads(n_threads)
    {
        const int tid = omp_get_thread_num();
        double *loc = tbuf + (size_t)tid * (size_t)total_cells;

        #pragma omp for schedule(guided, 32)
        for (int64_t orb = 0; orb < nt; orb++) {
            const double wp = w[2 * orb];
            const double wn = w[2 * orb + 1];
            const int64_t k0 = t_ptr[orb];
            const int64_t k1 = t_ptr[orb + 1];
            if (wp != 0.0 && wn != 0.0) {
                for (int64_t k = k0; k < k1; k++) {
                    const int32_t c = t_col[k];
                    const double v = (double)t_val[k];
                    loc[c] += wp * v;
                    loc[mirror_idx[c]] += wn * v;
                }
            } else if (wp != 0.0) {
                for (int64_t k = k0; k < k1; k++) {
                    loc[t_col[k]] += wp * (double)t_val[k];
                }
            } else if (wn != 0.0) {
                for (int64_t k = k0; k < k1; k++) {
                    loc[mirror_idx[t_col[k]]] += wn * (double)t_val[k];
                }
            }
        }

        #pragma omp for schedule(guided, 32)
        for (int64_t orb = 0; orb < nb; orb++) {
            const double wb = w_box[orb];
            if (wb != 0.0) {
                const int64_t k0 = b_ptr[orb];
                const int64_t k1 = b_ptr[orb + 1];
                for (int64_t k = k0; k < k1; k++) {
                    loc[b_col[k]] += wb * (double)b_val[k];
                }
            }
        }

        #pragma omp for schedule(static)
        for (int64_t c = 0; c < total_cells; c++) {
            double s = 0.0;
            for (int t = 0; t < n_threads; t++) {
                s += tbuf[(size_t)t * (size_t)total_cells + (size_t)c];
            }
            out_pm[c] = s;
        }
    }

    free(tbuf);
    return 0;
}

/*
 * Adjoint PM contraction: grad_w += H_pm^T @ g_pm (lock-free, exact float64).
 */
int pm_backward(
    const OrbitCSR *tube,
    const OrbitCSR *box,
    const int32_t *mirror_idx,
    const double *g_pm,
    double *grad_w,
    int n_threads)
{
    if (!tube || !box) return -1;
    const int64_t nt = tube->norb;
    const int64_t nb = box->norb;
    if (n_threads < 1) n_threads = 1;

    const int64_t *t_ptr = tube->indptr;
    const int32_t *t_col = tube->col;
    const float *t_val = tube->val;
    const int64_t *b_ptr = box->indptr;
    const int32_t *b_col = box->col;
    const float *b_val = box->val;
    double *gw_box = grad_w + 2 * nt;

    #pragma omp parallel num_threads(n_threads)
    {
        #pragma omp for schedule(guided, 32)
        for (int64_t orb = 0; orb < nt; orb++) {
            double gp = 0.0;
            double gn = 0.0;
            const int64_t k0 = t_ptr[orb];
            const int64_t k1 = t_ptr[orb + 1];
            for (int64_t k = k0; k < k1; k++) {
                const int32_t c = t_col[k];
                const double v = (double)t_val[k];
                gp += v * g_pm[c];
                gn += v * g_pm[mirror_idx[c]];
            }
            grad_w[2 * orb] += gp;
            grad_w[2 * orb + 1] += gn;
        }

        #pragma omp for schedule(guided, 32)
        for (int64_t orb = 0; orb < nb; orb++) {
            double gb = 0.0;
            const int64_t k0 = b_ptr[orb];
            const int64_t k1 = b_ptr[orb + 1];
            for (int64_t k = k0; k < k1; k++) {
                gb += (double)b_val[k] * g_pm[b_col[k]];
            }
            gw_box[orb] += gb;
        }
    }
    return 0;
}

/*
 * Exact per-star extended Poisson NLL (-ln L_ext), conditional shape NLL (-ln L_shape),
 * optional projected mass chi2 (if L_err != NULL, adds 0.5*chi2_prj gradient into g_h),
 * and exact analytical gradient g_h = dJ/dh.
 */
int eval_dataset_ext_nll_and_grad(
    int64_t n_ap,
    int64_t n_cells,
    const double *h,
    const double *L_obs,
    const double *L_err,
    const int64_t *ap_ptr,
    const int64_t *star_indptr,
    const int64_t *star_cell,
    const float *star_mass,
    double eps_floor,
    double *g_h,
    double *out_f_ext_ap,
    double *out_f_shape_ap,
    double *out_chi2_prj_ap,
    int64_t *out_n_clip,
    int n_threads)
{
    if (n_threads < 1) n_threads = 1;
    int64_t total_clip = 0;

    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 4) reduction(+:total_clip)
    for (int64_t a = 0; a < n_ap; a++) {
        const double *ha = h + a * n_cells;
        double *ga = g_h + a * n_cells;
        const double lobs = L_obs[a];
        const int64_t s0 = ap_ptr[a];
        const int64_t s1 = ap_ptr[a + 1];
        const double n_s = (double)(s1 - s0);

        double lmod = 0.0;
        for (int64_t c = 0; c < n_cells; c++) {
            lmod += ha[c];
        }

        double g_base = n_s / lobs;
        double c2_prj = 0.0;
        if (L_err != NULL) {
            const double err = L_err[a];
            const double diff = lmod - lobs;
            const double inv_var = 1.0 / (err * err);
            c2_prj = diff * diff * inv_var;
            g_base += diff * inv_var;
        }
        out_chi2_prj_ap[a] = c2_prj;

        for (int64_t c = 0; c < n_cells; c++) {
            ga[c] = g_base;
        }

        const double eps_a = eps_floor * lobs / (double)n_cells;
        double sum_log_q = 0.0;
        int64_t n_clip_a = 0;

        for (int64_t s = s0; s < s1; s++) {
            const int64_t k0 = star_indptr[s];
            const int64_t k1 = star_indptr[s + 1];
            double q_raw = 0.0;
            for (int64_t k = k0; k < k1; k++) {
                q_raw += (double)star_mass[k] * ha[star_cell[k]];
            }
            if (q_raw <= 0.0) n_clip_a++;
            double q = q_raw + eps_a;
            if (q < 1e-300) q = 1e-300;
            sum_log_q += log(q);
            const double inv_q = 1.0 / q;
            for (int64_t k = k0; k < k1; k++) {
                ga[star_cell[k]] -= (double)star_mass[k] * inv_q;
            }
        }
        total_clip += n_clip_a;

        /* -ln L_ext = N_a * (lmod/lobs - 1 + ln(lobs)) - sum_s ln(q_s) */
        out_f_ext_ap[a] = n_s * (lmod / lobs - 1.0 + log(lobs)) - sum_log_q;
        /* -ln L_shape = N_a * ln(lmod) - sum_s ln(q_s) */
        const double lmod_safe = (lmod > 1e-300) ? lmod : 1e-300;
        out_f_shape_ap[a] = n_s * log(lmod_safe) - sum_log_q;
    }

    *out_n_clip = total_clip;
    return 0;
}

/*
 * Accumulate exact star-Fisher cell-space Hessian F_a = sum_{s in a} (K_s K_s^T) / q_s^2
 * for every aperture a = 0 .. n_ap - 1 (output: dense float64 array of shape (n_ap, n_cells, n_cells)).
 * For 2D PM datasets where L_err != NULL, also adds the rank-1 projected-mass Hessian (1/L_err[a]^2) 1 1^T!
 */
int build_aperture_fisher(
    int64_t n_ap,
    int64_t n_cells,
    const double *h,
    const double *L_obs,
    const double *L_err,
    const int64_t *ap_ptr,
    const int64_t *star_indptr,
    const int64_t *star_cell,
    const float *star_mass,
    double eps_floor,
    double *out_fisher,
    int n_threads)
{
    if (n_threads < 1) n_threads = 1;
    const size_t mat_sz = (size_t)n_cells * (size_t)n_cells;

    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 4)
    for (int64_t a = 0; a < n_ap; a++) {
        const double *ha = h + a * n_cells;
        double *fa = out_fisher + (size_t)a * mat_sz;
        const double base_val = (L_err != NULL) ? (1.0 / (L_err[a] * L_err[a])) : 0.0;
        for (size_t idx = 0; idx < mat_sz; idx++) {
            fa[idx] = base_val;
        }

        const double eps_a = eps_floor * L_obs[a] / (double)n_cells;
        const int64_t s0 = ap_ptr[a];
        const int64_t s1 = ap_ptr[a + 1];

        for (int64_t s = s0; s < s1; s++) {
            const int64_t k0 = star_indptr[s];
            const int64_t k1 = star_indptr[s + 1];
            double q_raw = 0.0;
            for (int64_t k = k0; k < k1; k++) {
                q_raw += (double)star_mass[k] * ha[star_cell[k]];
            }
            double q = q_raw + eps_a;
            if (q < 1e-300) q = 1e-300;
            const double inv_q2 = 1.0 / (q * q);
            for (int64_t k = k0; k < k1; k++) {
                const int64_t ci = star_cell[k];
                const double wi = (double)star_mass[k] * inv_q2;
                double *row = fa + (size_t)ci * (size_t)n_cells;
                for (int64_t l = k0; l < k1; l++) {
                    row[star_cell[l]] += wi * (double)star_mass[l];
                }
            }
        }
    }
    return 0;
}

/*
 * Project the working-set orbits W (length n_w, indices in 0..2*n_tube+n_box-1)
 * through the per-aperture Fisher square-root factors R_a:
 *   B[row, j] = sum_{c in ap(row)} R_a[local_row, c] * H_pm[c, W[j]]
 *
 * Input layout of packed factors:
 *   - cell_to_ap[c] in 0..n_pm_ap-1 (which PM aperture owns flat cell c)
 *   - cell_local[c] in 0..n_cells_ap-1 (local cell index inside its aperture)
 *   - ap_mode_off[a] (starting row in B for aperture a; n_modes_a = ap_mode_off[a+1] - ap_mode_off[a])
 *   - ap_R_off[a] (offset into R_packed where R_a of shape (n_modes_a, n_cells_a) is stored in
 *     COLUMN-MAJOR order: R_a_col[c * n_modes_a + m] = R_a[m, c] for contiguous SIMD axpy!)
 * Output:
 *   - B_out of shape (n_w, total_modes) row-major (i.e. B_out[j, :] is column j of B,
 *     so H_W += B_out @ B_out.T via one BLAS dsyrk!).
 */
int pm_project_working_set(
    const OrbitCSR *tube,
    const OrbitCSR *box,
    const int32_t *mirror_idx,
    const int64_t *w_idx,
    int64_t n_w,
    const int32_t *cell_to_ap,
    const int32_t *cell_local,
    const int64_t *ap_mode_off,
    const int64_t *ap_R_off,
    const double *R_colmajor,
    int64_t total_modes,
    double *B_out,
    int n_threads)
{
    if (!tube || !box) return -1;
    if (n_threads < 1) n_threads = 1;
    const int64_t nt = tube->norb;
    const int64_t *t_ptr = tube->indptr;
    const int32_t *t_col = tube->col;
    const float *t_val = tube->val;
    const int64_t *b_ptr = box->indptr;
    const int32_t *b_col = box->col;
    const float *b_val = box->val;

    #pragma omp parallel for num_threads(n_threads) schedule(guided, 16)
    for (int64_t j = 0; j < n_w; j++) {
        double *bj = B_out + (size_t)j * (size_t)total_modes;
        memset(bj, 0, (size_t)total_modes * sizeof(double));
        const int64_t oid = w_idx[j];
        if (oid < 2 * nt) {
            const int64_t orb = oid >> 1;
            const int is_neg = (int)(oid & 1);
            const int64_t k0 = t_ptr[orb];
            const int64_t k1 = t_ptr[orb + 1];
            for (int64_t k = k0; k < k1; k++) {
                const int32_t c = is_neg ? mirror_idx[t_col[k]] : t_col[k];
                const double v = (double)t_val[k];
                const int32_t a = cell_to_ap[c];
                const int64_t m0 = ap_mode_off[a];
                const int64_t nm = ap_mode_off[a + 1] - m0;
                if (nm <= 0) continue;
                const double *rcol = R_colmajor + ap_R_off[a] + (size_t)cell_local[c] * (size_t)nm;
                double *dst = bj + m0;
                for (int64_t m = 0; m < nm; m++) {
                    dst[m] += v * rcol[m];
                }
            }
        } else {
            const int64_t orb = oid - 2 * nt;
            const int64_t k0 = b_ptr[orb];
            const int64_t k1 = b_ptr[orb + 1];
            for (int64_t k = k0; k < k1; k++) {
                const int32_t c = b_col[k];
                const double v = (double)b_val[k];
                const int32_t a = cell_to_ap[c];
                const int64_t m0 = ap_mode_off[a];
                const int64_t nm = ap_mode_off[a + 1] - m0;
                if (nm <= 0) continue;
                const double *rcol = R_colmajor + ap_R_off[a] + (size_t)cell_local[c] * (size_t)nm;
                double *dst = bj + m0;
                for (int64_t m = 0; m < nm; m++) {
                    dst[m] += v * rcol[m];
                }
            }
        }
    }
    return 0;
}
