#ifndef MTP_CEXT_KERNELS_H
#define MTP_CEXT_KERNELS_H

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ==========================================================================
 * Helper: Calculate Chebyshev polynomials and derivatives
 * ========================================================================== */
static inline void chebyshev_basis(
    double r_abs, int n_basis,
    double scaling, double min_dist, double max_dist,
    double *basis_vals, double *basis_derivs)
{
    /* Scale distance to [-1, 1] range */
    double x = 2.0 * (r_abs - min_dist) / (max_dist - min_dist) - 1.0;

    double scale_factor = 2.0 / (max_dist - min_dist);

    /* Apply smooth cutoff */
    double diff = max_dist - r_abs;
    double smooth_val = (diff > 0.0) ? scaling * diff * diff : 0.0;
    double smooth_deriv = (diff > 0.0) ? -2.0 * scaling * diff : 0.0;
    // double smooth_val = scaling * diff * diff;
    // double smooth_deriv = -2.0 * scaling * diff;

    /* T_0 = 1, T_0' = 0 */
    basis_vals[0] = smooth_val;
    basis_derivs[0] = smooth_deriv;

    /* T_1 = x, T_1' = 1 */
    basis_vals[1] = x * smooth_val;
    basis_derivs[1] = scale_factor * smooth_val + x * smooth_deriv;

    /* Recurrence: T_n = 2*x*T_{n-1} - T_{n-2} */
    for (int i = 2; i < n_basis; i++)
    {
        double t_curr = 2.0 * x * basis_vals[i - 1] - basis_vals[i - 2];
        double dt_curr = 2.0 * basis_vals[i - 1] * scale_factor +
                         2.0 * x * basis_derivs[i - 1] - basis_derivs[i - 2];

        basis_vals[i] = t_curr;
        basis_derivs[i] = dt_curr;
    }
}

/* ==========================================================================
 * Helper: Sum radial terms for given atom pair types
 * Processes basis input (either values or derivatives) into output
 * radial_coeffs[itype, jtype, irf, irb] layout in C-order (row-major)
 * input_basis layout: shape (n_basis, n_neighbors) in row-major order
 * ========================================================================== */
static inline void sum_radial_basis(
    int itype, const int *jtypes, int n_neighbors,
    const double *input_basis, int n_basis,
    const double *radial_coeffs, int species_count, int radial_funcs_count,
    double *output)
{
    int rfc = radial_funcs_count;
    int rbs = n_basis;

    /* Initialize output array */
    memset(output, 0, radial_funcs_count * n_neighbors * sizeof(double));

    for (int j = 0; j < n_neighbors; j++)
    {
        int jtype = jtypes[j];

        for (int irf = 0; irf < rfc; irf++)
        {
            double sum = 0.0;
            double c = 0.0;
            for (int irb = 0; irb < rbs; irb++)
            {
                /* Access: radial_coeffs[itype, jtype, irf, irb] */
                int coeff_idx = ((itype * species_count + jtype) * rfc + irf) * rbs + irb;
                /* Access input_basis[irb, j] via flat index: irb * n_neighbors + j */
                /* Use the Neumaier summation algorithm to reduce floating-point error */
                double x = radial_coeffs[coeff_idx] * input_basis[irb * n_neighbors + j];
                double t = sum + x;
                if (fabs(sum) >= fabs(x))
                    c += (sum - t) + x;
                else
                    c += (x - t) + sum;
                sum = t;
            }
            output[irf * n_neighbors + j] = sum + c;
        }
    }
}

/* ==========================================================================
 * Helper: table of unit-vector powers, pows[(k*3 + axis)*(max_pow+1) + p].
 * Caller frees. max_pow is the largest exponent in alpha_index_basic.
 * ========================================================================== */
static inline double *unit_pow_table(
    int n_neighbors, const double *r_unit,
    const int *alpha_index_basic, int n_basic, int *max_pow_out)
{
    int max_pow = 0;
    for (int i_aib = 0; i_aib < n_basic; i_aib++)
        for (int a = 1; a < 4; a++)
            if (alpha_index_basic[i_aib * 4 + a] > max_pow)
                max_pow = alpha_index_basic[i_aib * 4 + a];
    double *pows = (double *)malloc(n_neighbors * 3 * (max_pow + 1) * sizeof(double));
    for (int k = 0; k < n_neighbors; k++)
        for (int a = 0; a < 3; a++)
        {
            double *pa = pows + (k * 3 + a) * (max_pow + 1);
            pa[0] = 1.0;
            for (int p = 1; p <= max_pow; p++)
                pa[p] = pa[p - 1] * r_unit[k * 3 + a];
        }
    *max_pow_out = max_pow;
    return pows;
}

/* ==========================================================================
 * Calculate basic moment values and their jacobians w.r.t. atomic positions
 * ========================================================================== */
static inline void calc_basic_moments(
    int n_neighbors,
    const double *r_abs,
    const double *r_unit,
    const double *rf_vals,
    const double *drf_drs,
    const int *alpha_index_basic,
    int n_basic,
    double *moments_basic,
    double *moment_jacobian)
{
    int max_pow;
    double *pows = unit_pow_table(n_neighbors, r_unit, alpha_index_basic, n_basic, &max_pow);
    int np1 = max_pow + 1;

    for (int i_aib = 0; i_aib < n_basic; i_aib++)
    {
        int mu = alpha_index_basic[i_aib * 4 + 0];
        int xpow = alpha_index_basic[i_aib * 4 + 1];
        int ypow = alpha_index_basic[i_aib * 4 + 2];
        int zpow = alpha_index_basic[i_aib * 4 + 3];
        double ang_pow = (double)(xpow + ypow + zpow);
        double *jac = moment_jacobian + i_aib * n_neighbors * 3;
        double sum = 0.0;

        for (int k = 0; k < n_neighbors; k++)
        {
            const double *pk = pows + k * 3 * np1;
            double px = pk[xpow], py = pk[np1 + ypow], pz = pk[2 * np1 + zpow];
            double rf = rf_vals[mu * n_neighbors + k];
            double drf_dr = drf_drs[mu * n_neighbors + k];
            double angular = px * py * pz;

            sum += rf * angular;

            if (r_abs[k] > 1e-10)
            {
                double rf_r = rf / r_abs[k];
                double radial_jac = angular * (drf_dr - ang_pow * rf_r);
                double gx = xpow > 0 ? xpow * pk[xpow - 1] * py * pz : 0.0;
                double gy = ypow > 0 ? ypow * px * pk[np1 + ypow - 1] * pz : 0.0;
                double gz = zpow > 0 ? zpow * px * py * pk[2 * np1 + zpow - 1] : 0.0;
                jac[k * 3 + 0] = r_unit[k * 3 + 0] * radial_jac + rf_r * gx;
                jac[k * 3 + 1] = r_unit[k * 3 + 1] * radial_jac + rf_r * gy;
                jac[k * 3 + 2] = r_unit[k * 3 + 2] * radial_jac + rf_r * gz;
            }
        }
        moments_basic[i_aib] += sum;
    }
    free(pows);
}

/* ==========================================================================
 * Compute jacobians of basic moments w.r.t. radial coefficients
 * moment_jac_cs[i_aib, jtype, mu, i_rb] = rb_values[i_rb, j] * angular_factor
 * where mu is the radial function index from alpha_index_basic
 * Following numba's _calc_moment_basic_with_jacobian_radial_coeffs pattern
 * ========================================================================== */
static inline void calc_basic_moments_jac_radial_coeffs(
    int n_neighbors,
    const double *r_abs,
    const double *r_unit,
    const double *rb_vals,
    const double *rb_derivs,
    const int *alpha_index_basic,
    int n_basic,
    int species_count,
    const int *jtypes,
    int radial_funcs_count,
    int radial_basis_size,
    double *moment_jac_cs,
    double *moment_jac_rc)
{
    int rbs = radial_basis_size;
    int rfc = radial_funcs_count;
    int max_pow;
    double *pows = unit_pow_table(n_neighbors, r_unit, alpha_index_basic, n_basic, &max_pow);
    int np1 = max_pow + 1;

    for (int i_aib = 0; i_aib < n_basic; i_aib++)
    {
        int mu = alpha_index_basic[i_aib * 4 + 0];
        int xpow = alpha_index_basic[i_aib * 4 + 1];
        int ypow = alpha_index_basic[i_aib * 4 + 2];
        int zpow = alpha_index_basic[i_aib * 4 + 3];
        double xyzpow = (double)(xpow + ypow + zpow);

        for (int k = 0; k < n_neighbors; k++)
        {
            int jtype = jtypes[k];
            const double *pk = pows + k * 3 * np1;
            double px = pk[xpow], py = pk[np1 + ypow], pz = pk[2 * np1 + zpow];
            double angular = px * py * pz;
            double *cs = moment_jac_cs + ((i_aib * species_count + jtype) * rfc + mu) * rbs;

            for (int i_rb = 0; i_rb < rbs; i_rb++)
                cs[i_rb] += rb_vals[i_rb * n_neighbors + k] * angular;

            /* moment_jac_rc is optional: when NULL (fused path) the caller
             * folds these derivatives directly into tmp_dgdcs via
             * accumulate_dgdcs_dsdcs_fused, so the 16 MB buffer is never built. */
            if (moment_jac_rc && r_abs[k] > 1e-10)
            {
                double inv_r = 1.0 / r_abs[k];
                double gx = xpow > 0 ? xpow * pk[xpow - 1] * py * pz : 0.0;
                double gy = ypow > 0 ? ypow * px * pk[np1 + ypow - 1] * pz : 0.0;
                double gz = zpow > 0 ? zpow * px * py * pk[2 * np1 + zpow - 1] : 0.0;
                for (int i_rb = 0; i_rb < rbs; i_rb++)
                {
                    double rb_val = rb_vals[i_rb * n_neighbors + k];
                    double rb_der = rb_derivs[i_rb * n_neighbors + k];
                    double rad = angular * (rb_der - xyzpow * rb_val * inv_r);
                    int base_rc = ((((i_aib * species_count + jtype) * rfc + mu) * rbs + i_rb) * n_neighbors + k) * 3;
                    moment_jac_rc[base_rc + 0] += r_unit[k * 3 + 0] * rad + rb_val * gx * inv_r;
                    moment_jac_rc[base_rc + 1] += r_unit[k * 3 + 1] * rad + rb_val * gy * inv_r;
                    moment_jac_rc[base_rc + 2] += r_unit[k * 3 + 2] * rad + rb_val * gz * inv_r;
                }
            }
        }
    }
    free(pows);
}

/* ==========================================================================
 * Contract moments through contraction operations
 * Computes all alpha_moments from basic moments
 * ========================================================================== */
static inline void contract_moments_forward(
    double *moments,
    const int *alpha_index_times,
    int n_times)
{
    for (int i_t = 0; i_t < n_times; i_t++)
    {
        int i1 = alpha_index_times[i_t * 4 + 0];
        int i2 = alpha_index_times[i_t * 4 + 1];
        int mult = alpha_index_times[i_t * 4 + 2];
        int i3 = alpha_index_times[i_t * 4 + 3];
        moments[i3] += mult * moments[i1] * moments[i2];
    }
}

/* ==========================================================================
 * Contract moment jacobians through contraction operations
 * ========================================================================== */
static inline void contract_moment_jacobians_forward(
    const double *moments,
    double *moment_jacobians,
    const int *alpha_index_times,
    int n_times,
    int n_neighbors)
{
    int row = n_neighbors * 3;

    for (int i_t = 0; i_t < n_times; i_t++)
    {
        int i1 = alpha_index_times[i_t * 4 + 0];
        int i2 = alpha_index_times[i_t * 4 + 1];
        double mult = (double)alpha_index_times[i_t * 4 + 2];
        int i3 = alpha_index_times[i_t * 4 + 3];

        double c1 = mult * moments[i2];
        double c2 = mult * moments[i1];
        const double *restrict j1 = moment_jacobians + i1 * row;
        const double *restrict j2 = moment_jacobians + i2 * row;
        double *restrict j3 = moment_jacobians + i3 * row;

        for (int e = 0; e < row; e++)
            j3[e] += c1 * j1[e] + c2 * j2[e];
    }
}

/* ==========================================================================
 * Compute dedmb and dgdmb (backprop through moment contractions)
 *
 * Single forward-over-reverse sweep. alpha_index_times is topologically ordered
 * (i3 > i1, i2), so in reverse order dedmb[i3] and dgdmb[i3] are final by the
 * time a term with output i3 is visited.
 * ========================================================================== */
static inline void compute_dedmb_dgdmb(
    int n_neighbors,
    const int *alpha_index_times,
    int n_times,
    const int *alpha_moment_mapping,
    int n_alpha_scalar,
    const double *moment_coeffs,
    const double *moment_values,
    const double *moment_jac_rs,
    double *dedmb,
    double *dgdmb)
{
    int row = n_neighbors * 3;

    for (int i = 0; i < n_alpha_scalar; i++)
    {
        dedmb[alpha_moment_mapping[i]] = moment_coeffs[i];
    }

    for (int it = n_times - 1; it >= 0; it--)
    {
        int i1 = alpha_index_times[it * 4 + 0];
        int i2 = alpha_index_times[it * 4 + 1];
        double mult = (double)alpha_index_times[it * 4 + 2];
        int i3 = alpha_index_times[it * 4 + 3];

        double e3 = mult * dedmb[i3];
        double m1 = mult * moment_values[i1];
        double m2 = mult * moment_values[i2];

        dedmb[i1] += e3 * moment_values[i2];
        dedmb[i2] += e3 * moment_values[i1];

        const double *restrict g3 = dgdmb + i3 * row;
        const double *restrict j1 = moment_jac_rs + i1 * row;
        const double *restrict j2 = moment_jac_rs + i2 * row;

        if (i1 == i2)
        {
            double *restrict g1 = dgdmb + i1 * row;
            for (int e = 0; e < row; e++)
                g1[e] += 2.0 * (e3 * j2[e] + m2 * g3[e]);
        }
        else
        {
            double *restrict g1 = dgdmb + i1 * row;
            double *restrict g2 = dgdmb + i2 * row;
            for (int e = 0; e < row; e++)
            {
                double a = g3[e];
                g1[e] += e3 * j2[e] + m2 * a;
                g2[e] += e3 * j1[e] + m1 * a;
            }
        }
    }
}

/* ==========================================================================
 * Accumulate dgdcs/dsdcs — FUSED, mu-BLOCKED radial-coeff Jacobian.
 *
 * The consumer scratch tmp_dgdcs is block-diagonal in the radial-function index
 * mu: mu = alpha_index_basic[i_aib*4] is a function of the basic moment, so each
 * i_aib contributes only to its own mu-column. The previous version streamed the
 * full [species, rfc, rbs, n_neighbors, 3] scratch once per basic moment
 * (n_basic times), which spills cache and saturates DRAM bandwidth at high level.
 *
 * Here the basic moments are grouped by mu (CSR: mu_group_offsets/members, built
 * locally from alpha_index_basic — O(n_basic+rfc), negligible against the kernel's
 * O(n_basic*n_neighbors*rbs) work), and for each mu the recompute (Loop 1), the
 * moment_jac_cs contraction (Loop 2), and the neighbour scatter (Loop 3) are fused
 * over a single mu-slice of scratch — size species_count*rbs*n_neighbors*3 =
 * tmp_dgdcs / rfc. Only one slice is ever live, so the n_basic-fold reload of the
 * full scratch is eliminated. Grouping adds no extra operand reads (each i_aib is
 * touched once), and members are kept in ascending i_aib order so the accumulation
 * is bit-for-bit identical to the un-blocked version.
 * ========================================================================== */
static inline void accumulate_dgdcs_dsdcs_fused(
    int i,
    int itype,
    int n_atoms,
    int n_neighbors,
    const int *js_i,
    const double *rs_i,
    const double *r_abs,
    const double *r_unit,
    const double *rb_vals,
    const double *rb_derivs,
    const int *alpha_index_basic,
    int n_basic,
    int species_count,
    const int *jtypes,
    int radial_funcs_count,
    int radial_basis_size,
    const double *moment_jac_cs,
    const double *dedmb,
    const double *dgdmb,
    double *dgdcs,
    double *dsdcs)
{
    int rfc = radial_funcs_count;
    int rbs = radial_basis_size;

    /* Group basic moments by radial-function index mu (CSR). mu is a function of
     * i_aib (block-diagonal structure), so each i_aib lands in exactly one group.
     * Members are filled in ascending i_aib order to preserve accumulation order. */
    int *mu_group_offsets = (int *)calloc(rfc + 1, sizeof(int));
    int *mu_group_members = (int *)malloc(n_basic * sizeof(int));
    int *mu_cursor = (int *)malloc(rfc * sizeof(int));
    for (int i_aib = 0; i_aib < n_basic; i_aib++)
        mu_group_offsets[alpha_index_basic[i_aib * 4 + 0] + 1]++;
    for (int mu = 0; mu < rfc; mu++)
    {
        mu_group_offsets[mu + 1] += mu_group_offsets[mu];
        mu_cursor[mu] = mu_group_offsets[mu];
    }
    for (int i_aib = 0; i_aib < n_basic; i_aib++)
    {
        int mu = alpha_index_basic[i_aib * 4 + 0];
        mu_group_members[mu_cursor[mu]++] = i_aib;
    }
    free(mu_cursor);

    /* Per-mu scratch slice [species_count, rbs, n_neighbors, 3] = tmp_dgdcs / rfc.
     * Reused across mu; only one slice is ever resident. */
    int slice_size = species_count * rbs * n_neighbors * 3;
    double *slice = (double *)malloc(slice_size * sizeof(double));

    int max_pow;
    double *pows = unit_pow_table(n_neighbors, r_unit, alpha_index_basic, n_basic, &max_pow);
    double *omega = (double *)malloc(n_neighbors * sizeof(double));
    double *q = (double *)malloc(n_neighbors * 3 * sizeof(double));

    for (int mu = 0; mu < rfc; mu++)
    {
        int g_start = mu_group_offsets[mu];
        int g_end = mu_group_offsets[mu + 1];
        if (g_start == g_end)
            continue; /* no basic moment uses this radial function */

        memset(slice, 0, slice_size * sizeof(double));

        /* Loop 1: the derivative of basic moment i w.r.t. r_k is
         *   rb_der[rb,k] * r_unit_k * Y_i + rb_val[rb,k] * (grad Y_i - n_i r_unit_k Y_i) / r_k,
         * whose angular factors do not depend on rb. So dedmb is folded into
         * per-neighbour weights first (omega: scalar, q: 3-vector), and the rb
         * loop then runs once per neighbour instead of once per basic moment. */
        memset(omega, 0, n_neighbors * sizeof(double));
        memset(q, 0, n_neighbors * 3 * sizeof(double));
        for (int idx = g_start; idx < g_end; idx++)
        {
            int i_aib = mu_group_members[idx];
            int xpow = alpha_index_basic[i_aib * 4 + 1];
            int ypow = alpha_index_basic[i_aib * 4 + 2];
            int zpow = alpha_index_basic[i_aib * 4 + 3];
            double xyzpow = (double)(xpow + ypow + zpow);
            double w = dedmb[i_aib];

            for (int k = 0; k < n_neighbors; k++)
            {
                const double *pk = pows + k * 3 * (max_pow + 1);
                double px = pk[xpow];
                double py = pk[(max_pow + 1) + ypow];
                double pz = pk[2 * (max_pow + 1) + zpow];
                double angular = px * py * pz;
                double gx = xpow > 0 ? xpow * pk[xpow - 1] * py * pz : 0.0;
                double gy = ypow > 0 ? ypow * px * pk[(max_pow + 1) + ypow - 1] * pz : 0.0;
                double gz = zpow > 0 ? zpow * px * py * pk[2 * (max_pow + 1) + zpow - 1] : 0.0;
                double wa = w * angular;
                omega[k] += wa;
                q[k * 3 + 0] += w * gx - xyzpow * wa * r_unit[k * 3 + 0];
                q[k * 3 + 1] += w * gy - xyzpow * wa * r_unit[k * 3 + 1];
                q[k * 3 + 2] += w * gz - xyzpow * wa * r_unit[k * 3 + 2];
            }
        }
        for (int k = 0; k < n_neighbors; k++)
        {
            if (r_abs[k] <= 1e-10)
                continue;
            double inv_r = 1.0 / r_abs[k];
            double p0 = omega[k] * r_unit[k * 3 + 0];
            double p1 = omega[k] * r_unit[k * 3 + 1];
            double p2 = omega[k] * r_unit[k * 3 + 2];
            double q0 = q[k * 3 + 0] * inv_r;
            double q1 = q[k * 3 + 1] * inv_r;
            double q2 = q[k * 3 + 2] * inv_r;
            int jtype = jtypes[k];
            for (int i_rb = 0; i_rb < rbs; i_rb++)
            {
                double rb_val = rb_vals[i_rb * n_neighbors + k];
                double rb_der = rb_derivs[i_rb * n_neighbors + k];
                int base = ((jtype * rbs + i_rb) * n_neighbors + k) * 3;
                slice[base + 0] += rb_der * p0 + rb_val * q0;
                slice[base + 1] += rb_der * p1 + rb_val * q1;
                slice[base + 2] += rb_der * p2 + rb_val * q2;
            }
        }

        /* Loop 2 (contract moment_jac_cs * dgdmb) -> slice. mu is fixed, so we
         * index the single live mu-column of moment_jac_cs directly. */
        for (int idx = g_start; idx < g_end; idx++)
        {
            int iamc = mu_group_members[idx];
            int base_mb = (iamc * n_neighbors) * 3;

            for (int ispc = 0; ispc < species_count; ispc++)
            {
                for (int irb = 0; irb < rbs; irb++)
                {
                    int idx_cs = ((iamc * species_count + ispc) * rfc + mu) * rbs + irb;
                    double v0 = moment_jac_cs[idx_cs];

                    if (v0 == 0.0)
                        continue;

                    int base = (ispc * rbs + irb) * n_neighbors * 3;

                    for (int j = 0; j < n_neighbors; j++)
                    {
                        for (int ixyz = 0; ixyz < 3; ixyz++)
                        {
                            slice[base + j * 3 + ixyz] +=
                                v0 * dgdmb[base_mb + j * 3 + ixyz];
                        }
                    }
                }
            }
        }

        /* Loop 3 (neighbour scatter into dgdcs/dsdcs) at radial-func index mu. */
        for (int ispc = 0; ispc < species_count; ispc++)
        {
            for (int irb = 0; irb < rbs; irb++)
            {
                int base = (ispc * rbs + irb) * n_neighbors * 3;

                for (int k = 0; k < n_neighbors; k++)
                {
                    int j = js_i[k];

                    for (int ixyz = 0; ixyz < 3; ixyz++)
                    {
                        double v = slice[base + k * 3 + ixyz];

                        int idx_i = (((((itype * species_count + ispc) * rfc + mu) * rbs + irb) * n_atoms + i) * 3 + ixyz);
                        dgdcs[idx_i] -= v;

                        if (j >= 0 && j < n_atoms)
                        {
                            int idx_j = (((((itype * species_count + ispc) * rfc + mu) * rbs + irb) * n_atoms + j) * 3 + ixyz);
                            dgdcs[idx_j] += v;
                        }
                    }

                    for (int ixyz0 = 0; ixyz0 < 3; ixyz0++)
                    {
                        for (int ixyz1 = 0; ixyz1 < 3; ixyz1++)
                        {
                            double v = rs_i[k * 3 + ixyz0] * slice[base + k * 3 + ixyz1];
                            int idx_s = (((((itype * species_count + ispc) * rfc + mu) * rbs + irb) * 3 + ixyz0) * 3 + ixyz1);
                            dsdcs[idx_s] += v;
                        }
                    }
                }
            }
        }
    }

    free(slice);
    free(pows);
    free(omega);
    free(q);
    free(mu_group_offsets);
    free(mu_group_members);
}

/* ==========================================================================
 * Accumulate dgdcs/dsdcs by propagating tangents w.r.t. the radial coefficients
 * c = (species, mu, rb) instead of the neighbour positions.
 *
 * d(dE/dr)/dc = sum_b dw_b/dc * J_b + sum_b w_b * dJ_b/dc, with w = dedmb.
 * dw/dc is a forward-over-reverse sweep of width n_c = species*rfc*rbs, which
 * is narrower than the 3*n_neighbors of the dgdmb sweep when few species are
 * present. Computes dedmb as a by-product.
 * Workspaces tan/adj hold alpha_moments_count * n_c doubles each.
 * ========================================================================== */
static inline void accumulate_dgdcs_dsdcs_ctangent(
    int i,
    int itype,
    int n_atoms,
    int n_neighbors,
    const int *js_i,
    const double *rs_i,
    const double *r_abs,
    const double *r_unit,
    const double *rb_vals,
    const double *rb_derivs,
    const int *alpha_index_basic,
    int n_basic,
    const int *alpha_index_times,
    int n_times,
    int alpha_moments_count,
    const int *alpha_moment_mapping,
    int n_alpha_scalar,
    const double *moment_coeffs,
    const double *moment_values,
    const double *moment_jac_rs,
    int species_count,
    const int *jtypes,
    int radial_funcs_count,
    int radial_basis_size,
    const double *moment_jac_cs,
    double *dedmb,
    double *tan,
    double *adj,
    double *g,
    double *dgdcs,
    double *dsdcs)
{
    int rfc = radial_funcs_count;
    int rbs = radial_basis_size;
    int n_c = species_count * rfc * rbs;
    int row = n_neighbors * 3;

    /* Basic-moment rows of moment_jac_cs already have the [species, mu, rb] layout. */
    memcpy(tan, moment_jac_cs, (size_t)n_basic * n_c * sizeof(double));
    memset(tan + (size_t)n_basic * n_c, 0, (size_t)(alpha_moments_count - n_basic) * n_c * sizeof(double));
    memset(adj, 0, (size_t)alpha_moments_count * n_c * sizeof(double));

    for (int it = 0; it < n_times; it++)
    {
        int i1 = alpha_index_times[it * 4 + 0];
        int i2 = alpha_index_times[it * 4 + 1];
        double mult = (double)alpha_index_times[it * 4 + 2];
        int i3 = alpha_index_times[it * 4 + 3];
        double c1 = mult * moment_values[i2];
        double c2 = mult * moment_values[i1];
        const double *restrict t1 = tan + (size_t)i1 * n_c;
        const double *restrict t2 = tan + (size_t)i2 * n_c;
        double *restrict t3 = tan + (size_t)i3 * n_c;
        for (int e = 0; e < n_c; e++)
            t3[e] += c1 * t1[e] + c2 * t2[e];
    }

    for (int a = 0; a < n_alpha_scalar; a++)
        dedmb[alpha_moment_mapping[a]] = moment_coeffs[a];

    for (int it = n_times - 1; it >= 0; it--)
    {
        int i1 = alpha_index_times[it * 4 + 0];
        int i2 = alpha_index_times[it * 4 + 1];
        double mult = (double)alpha_index_times[it * 4 + 2];
        int i3 = alpha_index_times[it * 4 + 3];
        double e3 = mult * dedmb[i3];
        double m1 = mult * moment_values[i1];
        double m2 = mult * moment_values[i2];

        dedmb[i1] += e3 * moment_values[i2];
        dedmb[i2] += e3 * moment_values[i1];

        const double *restrict a3 = adj + (size_t)i3 * n_c;
        const double *restrict t1 = tan + (size_t)i1 * n_c;
        const double *restrict t2 = tan + (size_t)i2 * n_c;
        if (i1 == i2)
        {
            double *restrict a1 = adj + (size_t)i1 * n_c;
            for (int e = 0; e < n_c; e++)
                a1[e] += 2.0 * (e3 * t2[e] + m2 * a3[e]);
        }
        else
        {
            double *restrict a1 = adj + (size_t)i1 * n_c;
            double *restrict a2 = adj + (size_t)i2 * n_c;
            for (int e = 0; e < n_c; e++)
            {
                double x = a3[e];
                a1[e] += e3 * t2[e] + m2 * x;
                a2[e] += e3 * t1[e] + m1 * x;
            }
        }
    }

    /* g[c][k][xyz] = sum_b adj[b][c] * J_b[k][xyz] */
    memset(g, 0, (size_t)n_c * row * sizeof(double));
    for (int b = 0; b < n_basic; b++)
    {
        const double *restrict jb = moment_jac_rs + (size_t)b * row;
        const double *ab = adj + (size_t)b * n_c;
        for (int c = 0; c < n_c; c++)
        {
            double u = ab[c];
            if (u == 0.0)
                continue;
            double *restrict gc = g + (size_t)c * row;
            for (int e = 0; e < row; e++)
                gc[e] += u * jb[e];
        }
    }

    /* sum_b w_b dJ_b/dc, factored over rb as in accumulate_dgdcs_dsdcs_fused. */
    int max_pow;
    double *pows = unit_pow_table(n_neighbors, r_unit, alpha_index_basic, n_basic, &max_pow);
    int np1 = max_pow + 1;
    double *omega = (double *)malloc(rfc * n_neighbors * sizeof(double));
    double *q = (double *)malloc(rfc * n_neighbors * 3 * sizeof(double));
    memset(omega, 0, rfc * n_neighbors * sizeof(double));
    memset(q, 0, rfc * n_neighbors * 3 * sizeof(double));
    for (int b = 0; b < n_basic; b++)
    {
        int mu = alpha_index_basic[b * 4 + 0];
        int xpow = alpha_index_basic[b * 4 + 1];
        int ypow = alpha_index_basic[b * 4 + 2];
        int zpow = alpha_index_basic[b * 4 + 3];
        double xyzpow = (double)(xpow + ypow + zpow);
        double w = dedmb[b];
        double *om = omega + mu * n_neighbors;
        double *qm = q + mu * n_neighbors * 3;
        for (int k = 0; k < n_neighbors; k++)
        {
            const double *pk = pows + k * 3 * np1;
            double px = pk[xpow], py = pk[np1 + ypow], pz = pk[2 * np1 + zpow];
            double wa = w * px * py * pz;
            double gx = xpow > 0 ? xpow * pk[xpow - 1] * py * pz : 0.0;
            double gy = ypow > 0 ? ypow * px * pk[np1 + ypow - 1] * pz : 0.0;
            double gz = zpow > 0 ? zpow * px * py * pk[2 * np1 + zpow - 1] : 0.0;
            om[k] += wa;
            qm[k * 3 + 0] += w * gx - xyzpow * wa * r_unit[k * 3 + 0];
            qm[k * 3 + 1] += w * gy - xyzpow * wa * r_unit[k * 3 + 1];
            qm[k * 3 + 2] += w * gz - xyzpow * wa * r_unit[k * 3 + 2];
        }
    }
    for (int mu = 0; mu < rfc; mu++)
    {
        for (int k = 0; k < n_neighbors; k++)
        {
            if (r_abs[k] <= 1e-10)
                continue;
            double inv_r = 1.0 / r_abs[k];
            double om = omega[mu * n_neighbors + k];
            const double *qk = q + (mu * n_neighbors + k) * 3;
            int jtype = jtypes[k];
            for (int i_rb = 0; i_rb < rbs; i_rb++)
            {
                double rb_val = rb_vals[i_rb * n_neighbors + k] * inv_r;
                double rb_der = rb_derivs[i_rb * n_neighbors + k] * om;
                double *gk = g + ((size_t)((jtype * rfc + mu) * rbs + i_rb) * row) + k * 3;
                gk[0] += rb_der * r_unit[k * 3 + 0] + rb_val * qk[0];
                gk[1] += rb_der * r_unit[k * 3 + 1] + rb_val * qk[1];
                gk[2] += rb_der * r_unit[k * 3 + 2] + rb_val * qk[2];
            }
        }
    }
    free(pows);
    free(omega);
    free(q);

    /* Neighbour scatter into dgdcs/dsdcs. */
    for (int c = 0; c < n_c; c++)
    {
        const double *gc = g + (size_t)c * row;
        size_t out = (size_t)itype * n_c + c;
        double *dg = dgdcs + out * n_atoms * 3;
        double *ds = dsdcs + out * 9;
        for (int k = 0; k < n_neighbors; k++)
        {
            int j = js_i[k];
            for (int ixyz = 0; ixyz < 3; ixyz++)
            {
                double v = gc[k * 3 + ixyz];
                dg[i * 3 + ixyz] -= v;
                if (j >= 0 && j < n_atoms)
                    dg[j * 3 + ixyz] += v;
            }
            for (int ixyz0 = 0; ixyz0 < 3; ixyz0++)
                for (int ixyz1 = 0; ixyz1 < 3; ixyz1++)
                    ds[ixyz0 * 3 + ixyz1] += rs_i[k * 3 + ixyz0] * gc[k * 3 + ixyz1];
        }
    }
}

/* ==========================================================================
 * Accumulate mbd.dvdcs from basic moment jacobians
 * ========================================================================== */
static inline void accumulate_mbd_dvdcs(
    int i,
    int itype,
    int n_atoms,
    int n_basic,
    int species_count,
    int radial_funcs_count,
    int radial_basis_size,
    const double *moment_jac_cs,
    const double *dedmb,
    double *dvdcs)
{
    int rbs = radial_basis_size;
    int rfc = radial_funcs_count;

    for (int iamc = 0; iamc < n_basic; iamc++)
    {
        double v1 = dedmb[iamc];

        for (int jtype_idx = 0; jtype_idx < species_count; jtype_idx++)
        {
            for (int irf = 0; irf < rfc; irf++)
            {
                for (int irb = 0; irb < rbs; irb++)
                {
                    int mjac_idx = ((iamc * species_count + jtype_idx) * rfc + irf) * rbs + irb;
                    double mjac_val = moment_jac_cs[mjac_idx];

                    int dvdcs_idx = (((itype * species_count + jtype_idx) * rfc + irf) * rbs + irb) * n_atoms + i;
                    dvdcs[dvdcs_idx] += mjac_val * v1;
                }
            }
        }
    }
}

/* ==========================================================================
 * Accumulate mapped moments into mbd_vatoms
 * ========================================================================== */
static inline void accumulate_mbd_vatoms(
    int i,
    int n_atoms,
    int n_alpha_scalar,
    const int *alpha_moment_mapping,
    const double *m,
    double *mbd_vatoms)
{
    for (int iamc = 0; iamc < n_alpha_scalar; iamc++)
    {
        mbd_vatoms[iamc * n_atoms + i] += m[alpha_moment_mapping[iamc]];
    }
}

/* ==========================================================================
 * Accumulate mbd.dbdris and mbd.dbdeps from moment jacobians
 * ========================================================================== */
static inline void accumulate_mbd_dbdris_dbdeps(
    int i,
    int n_atoms,
    int n_neighbors,
    const int *js_i,
    const double *rs_i,
    int n_alpha_scalar,
    const int *alpha_moment_mapping,
    const double *m_jac,
    double *mbd_dbdris,
    double *mbd_dbdeps)
{
    for (int iamc = 0; iamc < n_alpha_scalar; iamc++)
    {
        int alpha_idx = alpha_moment_mapping[iamc];

        for (int k = 0; k < n_neighbors; k++)
        {
            int j = js_i[k];

            for (int ixyz = 0; ixyz < 3; ixyz++)
            {
                double jac_contrib = m_jac[(alpha_idx * n_neighbors + k) * 3 + ixyz];

                mbd_dbdris[iamc * n_atoms * 3 + i * 3 + ixyz] -= jac_contrib;

                if (j >= 0 && j < n_atoms)
                {
                    mbd_dbdris[iamc * n_atoms * 3 + j * 3 + ixyz] += jac_contrib;
                }

                for (int ixyz1 = 0; ixyz1 < 3; ixyz1++)
                {
                    double stress_contrib = jac_contrib * rs_i[k * 3 + ixyz1];
                    mbd_dbdeps[iamc * 3 * 3 + ixyz * 3 + ixyz1] += stress_contrib;
                }
            }
        }
    }
}

/* ==========================================================================
 * Backward jacobian accumulation for run mode.  Assumes moment_values has
 * already been forward-contracted.  Seeds dedmb from moment_coeffs at
 * scalar-moment indices, back-propagates through contractions, then accumulates
 * gradient from the uncontracted basic jacobian.
 * ========================================================================== */
static inline void contract_moment_jacobians_backwards(
    int n_basic,
    int alpha_moments_count,
    int n_alpha_scalar,
    const int *alpha_moment_mapping,
    const int *alpha_index_times,
    int n_times,
    const double *moment_coeffs,
    const double *moment_values,
    const double *moment_jac,
    int n_neighbors,
    double *grad)
{
    double *dedmb = (double *)calloc(alpha_moments_count, sizeof(double));
    for (int i = 0; i < n_alpha_scalar; i++)
    {
        dedmb[alpha_moment_mapping[i]] = moment_coeffs[i];
    }

    for (int it = n_times - 1; it >= 0; it--)
    {
        int i1 = alpha_index_times[it * 4 + 0];
        int i2 = alpha_index_times[it * 4 + 1];
        int mult = alpha_index_times[it * 4 + 2];
        int i3 = alpha_index_times[it * 4 + 3];

        dedmb[i2] += dedmb[i3] * mult * moment_values[i1];
        dedmb[i1] += dedmb[i3] * mult * moment_values[i2];
    }

    for (int aib = 0; aib < n_basic; aib++)
    {
        double der = dedmb[aib];
        for (int j = 0; j < n_neighbors; j++)
        {
            int base = (aib * n_neighbors + j) * 3;
            grad[j * 3 + 0] += der * moment_jac[base + 0];
            grad[j * 3 + 1] += der * moment_jac[base + 1];
            grad[j * 3 + 2] += der * moment_jac[base + 2];
        }
    }

    free(dedmb);
}

/* ==========================================================================
 * Helper: Calculate distances and unit vectors
 * ========================================================================== */
static inline void calc_distances_and_unit_vectors(
    int n_neighbors,
    const double *rs_i,
    double *r_abs,
    double *r_unit)
{
    for (int k = 0; k < n_neighbors; k++)
    {
        double rx = rs_i[k * 3 + 0];
        double ry = rs_i[k * 3 + 1];
        double rz = rs_i[k * 3 + 2];
        r_abs[k] = sqrt(rx * rx + ry * ry + rz * rz);

        if (r_abs[k] > 1e-10)
        {
            r_unit[k * 3 + 0] = rx / r_abs[k];
            r_unit[k * 3 + 1] = ry / r_abs[k];
            r_unit[k * 3 + 2] = rz / r_abs[k];
        }
        else
        {
            r_unit[k * 3 + 0] = 0.0;
            r_unit[k * 3 + 1] = 0.0;
            r_unit[k * 3 + 2] = 0.0;
        }
    }
}

/* ==========================================================================
 * Helper: Store radial basis values and derivatives for training mode
 * ========================================================================== */
static inline void store_radial_basis_train(
    int i, int itype, int n_atoms, int n_neighbors, int species_count, int rbs,
    const int *jtype_i,
    const int *js_i,
    const double *r_abs, const double *r_unit, const double *r_i,
    const double *radial_basis, const double *drb_drs,
    double *rbd_values,
    double *rbd_dqdris,
    double *rbd_dqdeps)
{
    for (int irb = 0; irb < rbs; irb++)
    {
        for (int k = 0; k < n_neighbors; k++)
        {
            int jtype = jtype_i[k];
            int j = js_i[k];
            double rb_val = radial_basis[irb * n_neighbors + k];
            double rb_deriv = drb_drs[irb * n_neighbors + k];

            /* Store radial basis values: rbd_values[itype][jtype][irb] */
            int idx_val = ((itype * species_count + jtype) * rbs + irb);
            rbd_values[idx_val] += rb_val;

            if (r_abs[k] > 1e-10)
            {
                /* Store derivatives w.r.t. atomic positions */
                for (int xyz = 0; xyz < 3; xyz++)
                {
                    double tmp = rb_deriv * r_unit[k * 3 + xyz];

                    /* dqdris[itype][jtype][irb][atom_i][xyz] -= tmp */
                    int idx_i = ((itype * species_count + jtype) * rbs + irb) * n_atoms * 3 + i * 3 + xyz;
                    rbd_dqdris[idx_i] -= tmp;

                    /* dqdris[itype][jtype][irb][atom_j][xyz] += tmp (if j is valid) */
                    if (j >= 0 && j < n_atoms)
                    {
                        int idx_j = ((itype * species_count + jtype) * rbs + irb) * n_atoms * 3 + j * 3 + xyz;
                        rbd_dqdris[idx_j] += tmp;
                    }

                    /* Store derivatives w.r.t. strain: dqdeps[itype][jtype][irb][xyz1][xyz2] */
                    for (int xyz2 = 0; xyz2 < 3; xyz2++)
                    {
                        double tmp_eps = tmp * r_i[k * 3 + xyz2];
                        int idx_eps = ((itype * species_count + jtype) * rbs + irb) * 3 * 3 + xyz * 3 + xyz2;
                        rbd_dqdeps[idx_eps] += tmp_eps;
                    }
                }
            }
        }
    }
}

#endif /* MTP_CEXT_KERNELS_H */
