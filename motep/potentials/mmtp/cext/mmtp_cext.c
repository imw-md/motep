#include "mmtp_cext.h"
#include "mmtp_cext_kernels.h"

/* ==========================================================================
 * Main run mode calculation
 * ========================================================================== */
void calc_mag_run(
    int n_atoms, int n_neighbors,
    const double *rs,
    const int *js,
    const double *ms,
    const int *itypes, const int *jtype,
    double scaling, double min_dist, double max_dist,
    const double *min_mag, const double *max_mag,
    int rad_basis_size,
    int mag_basis_size,
    int mag_basis_type,
    int onsite_basis_size,
    int onsite_basis_type,
    const double *min_onsite, const double *max_onsite,
    const double *radial_coeffs,
    int species_count, int radial_funcs_count,
    const double *species_coeffs,
    int alpha_moments_count,
    const int *alpha_moment_mapping,
    int n_alpha_scalar,
    const int *alpha_index_basic,
    int n_basic,
    const int *alpha_index_times,
    int n_times,
    const double *moment_coeffs,
    double *energies,
    double *gradient,
    double *grad_mag_i,
    double *grad_mag_j,
    double *mbd_vatoms,
    double *onsite_phi,
    double *onsite_mgrad)
{
    int rbs = rad_basis_size;
    int mbs = mag_basis_size;
    int nrb = rbs * mbs * mbs;
    int obs = onsite_basis_size;

    /* --- Onsite energy; its gradient is added after the neighbor reduction --- */
    double *phi = (double *)malloc(obs * sizeof(double));
    double *dphi = (double *)malloc(obs * sizeof(double));
    for (int i = 0; i < n_atoms; i++)
    {
        int itype = itypes[i];
        calc_onsite_basis(ms[i], obs, min_onsite[itype], max_onsite[itype], phi, dphi);
        energies[i] = 0.0;
        onsite_mgrad[i] = 0.0;
        for (int k = 0; k < obs; k++)
        {
            double c = species_coeffs[itype * obs + k];
            energies[i] += c * phi[k];
            onsite_mgrad[i] += c * dphi[k];
            onsite_phi[i * obs + k] = phi[k];
        }
    }
    free(phi);
    free(dphi);

    memset(gradient, 0, n_atoms * n_neighbors * 3 * sizeof(double));
    memset(grad_mag_i, 0, n_atoms * n_neighbors * sizeof(double));
    memset(grad_mag_j, 0, n_atoms * n_neighbors * sizeof(double));

    for (int i = 0; i < n_atoms; i++)
    {
        int itype = itypes[i];
        const double *rs_i = rs + i * n_neighbors * 3;
        const int *js_i = js + i * n_neighbors;
        const int *jtype_i = jtype + i * n_neighbors;
        double *grad_i = gradient + i * n_neighbors * 3;
        double *grad_mi_i = grad_mag_i + i * n_neighbors;
        double *grad_mj_i = grad_mag_j + i * n_neighbors;

        double *r_abs = (double *)malloc(n_neighbors * sizeof(double));
        double *r_unit = (double *)malloc(n_neighbors * 3 * sizeof(double));

        calc_distances_and_unit_vectors(n_neighbors, rs_i, r_abs, r_unit);

        double *basis = (double *)malloc(4 * nrb * n_neighbors * sizeof(double));
        double *dbdrs = basis + nrb * n_neighbors;
        double *dbdmis = dbdrs + nrb * n_neighbors;
        double *dbdmjs = dbdmis + nrb * n_neighbors;

        double *ms_neighbors = (double *)malloc(n_neighbors * sizeof(double));
        for (int k = 0; k < n_neighbors; k++)
        {
            int j = js_i[k];
            ms_neighbors[k] = (j >= 0 && j < n_atoms) ? ms[j] : 0.0;
        }

        calc_radial_and_mag_basis(
            n_neighbors,
            r_abs,
            ms_neighbors,
            rbs,
            mbs,
            mag_basis_type,
            scaling,
            min_dist,
            max_dist,
            ms[i],
            itype, jtype_i,
            min_mag,
            max_mag,
            basis,
            dbdrs,
            dbdmis,
            dbdmjs);

        double *radial_funcs = (double *)malloc(4 * radial_funcs_count * n_neighbors * sizeof(double));
        double *drf_drs = radial_funcs + radial_funcs_count * n_neighbors;
        double *drf_dmis = drf_drs + radial_funcs_count * n_neighbors;
        double *drf_dmjs = drf_dmis + radial_funcs_count * n_neighbors;

        sum_radial_basis(itype, jtype_i, n_neighbors,
                         basis, nrb,
                         radial_coeffs, species_count, radial_funcs_count,
                         radial_funcs);

        sum_radial_basis(itype, jtype_i, n_neighbors,
                         dbdrs, nrb,
                         radial_coeffs, species_count, radial_funcs_count,
                         drf_drs);

        sum_radial_basis(itype, jtype_i, n_neighbors,
                         dbdmis, nrb,
                         radial_coeffs, species_count, radial_funcs_count,
                         drf_dmis);

        sum_radial_basis(itype, jtype_i, n_neighbors,
                         dbdmjs, nrb,
                         radial_coeffs, species_count, radial_funcs_count,
                         drf_dmjs);

        double *moment_values = (double *)calloc(alpha_moments_count, sizeof(double));
        double *moment_jac_rs = (double *)calloc(alpha_moments_count * n_neighbors * 3, sizeof(double));
        double *moment_jac_mis = (double *)calloc(alpha_moments_count * n_neighbors, sizeof(double));
        double *moment_jac_mjs = (double *)calloc(alpha_moments_count * n_neighbors, sizeof(double));

        calc_mag_basic_moments(
            n_neighbors,
            r_abs,
            r_unit,
            radial_funcs,
            drf_drs,
            drf_dmis,
            drf_dmjs,
            alpha_index_basic,
            n_basic,
            moment_values,
            moment_jac_rs,
            moment_jac_mis,
            moment_jac_mjs);

        mag_contract_moments_backwards(
            n_basic,
            alpha_moments_count,
            n_alpha_scalar,
            alpha_moment_mapping,
            alpha_index_times,
            n_times,
            moment_coeffs,
            moment_values,
            moment_jac_rs,
            moment_jac_mis,
            moment_jac_mjs,
            n_neighbors,
            grad_i,
            grad_mi_i,
            grad_mj_i);

        for (int i_am = 0; i_am < n_alpha_scalar; i_am++)
        {
            int idx = alpha_moment_mapping[i_am];
            energies[i] += moment_coeffs[i_am] * moment_values[idx];
        }

        accumulate_mbd_vatoms(
            i,
            n_atoms,
            n_alpha_scalar,
            alpha_moment_mapping,
            moment_values,
            mbd_vatoms);

        free(r_abs);
        free(r_unit);
        free(basis);
        free(ms_neighbors);
        free(radial_funcs);
        free(moment_values);
        free(moment_jac_rs);
        free(moment_jac_mis);
        free(moment_jac_mjs);
    }
}

/* ==========================================================================
 * Calculate forces from gradients
 * ========================================================================== */
void calc_forces_from_gradient(
    const double *gradient,
    const int *js,
    int n_atoms, int n_neighbors,
    double *forces)
{
    memset(forces, 0, n_atoms * 3 * sizeof(double));

    for (int i = 0; i < n_atoms; i++)
    {
        for (int k = 0; k < n_neighbors; k++)
        {
            int j = js[i * n_neighbors + k];
            if (j < 0)
                continue;
            for (int xyz = 0; xyz < 3; xyz++)
            {
                double grad_val = gradient[(i * n_neighbors + k) * 3 + xyz];
                forces[i * 3 + xyz] += grad_val;
                forces[j * 3 + xyz] -= grad_val;
            }
        }
    }
}

/* ==========================================================================
 * Calculate magnetic gradients from per-pair gradients
 * ========================================================================== */
void calc_mgrad_from_gradient(
    const double *grad_mag_i,
    const double *grad_mag_j,
    const int *js,
    int n_atoms, int n_neighbors,
    double *mgrad)
{
    memset(mgrad, 0, n_atoms * sizeof(double));

    for (int i = 0; i < n_atoms; i++)
    {
        for (int k = 0; k < n_neighbors; k++)
        {
            int j = js[i * n_neighbors + k];
            if (j < 0)
                continue;
            double gmi = grad_mag_i[i * n_neighbors + k];
            double gmj = grad_mag_j[i * n_neighbors + k];
            mgrad[i] += gmi;
            mgrad[j] += gmj;
        }
    }
}
/* ==========================================================================
 * Training mode calculation
 * ========================================================================== */
void calc_mag_train(
    int n_atoms, int n_neighbors,
    const double *rs,
    const int *js,
    const double *ms,
    const int *itypes,
    const int *jtype,
    double scaling, double min_dist, double max_dist,
    const double *min_mag, const double *max_mag,
    int rad_basis_size,
    int mag_basis_size,
    int mag_basis_type,
    int onsite_basis_size,
    int onsite_basis_type,
    const double *min_onsite, const double *max_onsite,
    const double *radial_coeffs,
    int species_count, int radial_funcs_count,
    const double *species_coeffs,
    int alpha_moments_count,
    const int *alpha_moment_mapping,
    int n_alpha_scalar,
    const int *alpha_index_basic,
    int n_basic,
    const int *alpha_index_times,
    int n_times,
    const double *moment_coeffs,
    double *energies,
    double *rbd_values,
    double *rbd_dqdris,
    double *rbd_dqdeps,
    double *mbd_vatoms,
    double *mbd_dbdris,
    double *mbd_dbdeps,
    double *mbd_dvdcs,
    double *mbd_dgdcs,
    double *mbd_dsdcs,
    double *onsite_phi,
    int radial)
{
    int rbs = rad_basis_size;
    int mbs = mag_basis_size;
    int nrb = rbs * mbs * mbs;
    int obs = onsite_basis_size;

    /* --- Onsite energy and basis values (for dE/d species_coeffs) --- */
    double *phi = (double *)malloc(obs * sizeof(double));
    double *dphi = (double *)malloc(obs * sizeof(double));
    for (int i = 0; i < n_atoms; i++)
    {
        int itype = itypes[i];
        calc_onsite_basis(ms[i], obs, min_onsite[itype], max_onsite[itype], phi, dphi);
        energies[i] = 0.0;
        for (int k = 0; k < obs; k++)
        {
            double c = species_coeffs[itype * obs + k];
            energies[i] += c * phi[k];
            onsite_phi[i * obs + k] = phi[k];
        }
    }
    free(phi);
    free(dphi);

    size_t jac_size = (size_t)alpha_moments_count * n_neighbors * 3;
    size_t cs_size = (size_t)n_basic * species_count * radial_funcs_count * nrb;
    double *moment_values = (double *)malloc(alpha_moments_count * sizeof(double));
    double *moment_jac_rs = (double *)malloc(jac_size * sizeof(double));
    double *dedmb = radial ? (double *)malloc(alpha_moments_count * sizeof(double)) : NULL;
    double *dgdmb = radial ? (double *)malloc(jac_size * sizeof(double)) : NULL;
    double *moment_jac_cs = radial ? (double *)malloc(cs_size * sizeof(double)) : NULL;

    for (int i = 0; i < n_atoms; i++)
    {
        int itype = itypes[i];
        const double *rs_i = rs + i * n_neighbors * 3;
        const int *js_i = js + i * n_neighbors;
        const int *jtype_i = jtype + i * n_neighbors;

        double *r_abs = (double *)malloc(n_neighbors * sizeof(double));
        double *r_unit = (double *)malloc(n_neighbors * 3 * sizeof(double));

        calc_distances_and_unit_vectors(n_neighbors, rs_i, r_abs, r_unit);

        double *basis = (double *)malloc(2 * nrb * n_neighbors * sizeof(double));
        double *dbdrs = basis + nrb * n_neighbors;

        double *ms_neighbors = (double *)malloc(n_neighbors * sizeof(double));
        for (int k = 0; k < n_neighbors; k++)
        {
            int j = js_i[k];
            ms_neighbors[k] = (j >= 0 && j < n_atoms) ? ms[j] : 0.0;
        }

        calc_radial_and_mag_basis(
            n_neighbors,
            r_abs,
            ms_neighbors,
            rbs,
            mbs,
            mag_basis_type,
            scaling,
            min_dist,
            max_dist,
            ms[i],
            itype, jtype_i,
            min_mag,
            max_mag,
            basis,
            dbdrs,
            NULL,
            NULL);

        if (radial)
        {
            store_radial_basis_train(
                i, itype, n_atoms, n_neighbors, species_count, nrb,
                jtype_i, js_i,
                r_abs, r_unit, rs_i,
                basis, dbdrs,
                rbd_values, rbd_dqdris, rbd_dqdeps);
        }

        double *radial_funcs = (double *)malloc(2 * radial_funcs_count * n_neighbors * sizeof(double));
        double *drf_drs = radial_funcs + radial_funcs_count * n_neighbors;

        sum_radial_basis(itype, jtype_i, n_neighbors,
                         basis, nrb,
                         radial_coeffs, species_count, radial_funcs_count,
                         radial_funcs);

        sum_radial_basis(itype, jtype_i, n_neighbors,
                         dbdrs, nrb,
                         radial_coeffs, species_count, radial_funcs_count,
                         drf_drs);

        memset(moment_values, 0, alpha_moments_count * sizeof(double));
        memset(moment_jac_rs, 0, jac_size * sizeof(double));

        calc_basic_moments(
            n_neighbors,
            r_abs,
            r_unit,
            radial_funcs,
            drf_drs,
            alpha_index_basic,
            n_basic,
            moment_values,
            moment_jac_rs);

        /* Contract + backprop first so the fused radial-coeff Jacobian below can
         * fold dedmb in on the fly (see mtp cext calc_train for the rationale). */
        contract_moments_forward(moment_values, alpha_index_times, n_times);

        contract_moment_jacobians_forward(moment_values, moment_jac_rs, alpha_index_times, n_times, n_neighbors);

        if (radial)
        {
            memset(dedmb, 0, alpha_moments_count * sizeof(double));
            memset(dgdmb, 0, jac_size * sizeof(double));

            compute_dedmb_dgdmb(
                n_neighbors,
                alpha_index_times,
                n_times,
                alpha_moment_mapping,
                n_alpha_scalar,
                moment_coeffs,
                moment_values,
                moment_jac_rs,
                dedmb,
                dgdmb);

            /* Only moment_jac_cs is materialized; moment_jac_rc is skipped by
             * passing NULL and folded in by accumulate_dgdcs_dsdcs_fused. */
            memset(moment_jac_cs, 0, cs_size * sizeof(double));

            calc_basic_moments_jac_radial_coeffs(
                n_neighbors, r_abs, r_unit, basis, dbdrs,
                alpha_index_basic, n_basic,
                species_count, jtype_i,
                radial_funcs_count, nrb,
                moment_jac_cs, NULL);

            accumulate_mbd_dvdcs(
                i,
                itype,
                n_atoms,
                n_basic,
                species_count,
                radial_funcs_count,
                nrb,
                moment_jac_cs,
                dedmb,
                mbd_dvdcs);

            accumulate_dgdcs_dsdcs_fused(
                i,
                itype,
                n_atoms,
                n_neighbors,
                js_i,
                rs_i,
                r_abs,
                r_unit,
                basis,
                dbdrs,
                alpha_index_basic,
                n_basic,
                species_count,
                jtype_i,
                radial_funcs_count,
                nrb,
                moment_jac_cs,
                dedmb,
                dgdmb,
                mbd_dgdcs,
                mbd_dsdcs);
        }

        accumulate_mbd_vatoms(
            i,
            n_atoms,
            n_alpha_scalar,
            alpha_moment_mapping,
            moment_values,
            mbd_vatoms);

        accumulate_mbd_dbdris_dbdeps(
            i,
            n_atoms,
            n_neighbors,
            js_i,
            rs_i,
            n_alpha_scalar,
            alpha_moment_mapping,
            moment_jac_rs,
            mbd_dbdris,
            mbd_dbdeps);

        for (int iamc = 0; iamc < n_alpha_scalar; iamc++)
        {
            int alpha_idx = alpha_moment_mapping[iamc];
            energies[i] += moment_coeffs[iamc] * moment_values[alpha_idx];
        }

        free(r_abs);
        free(r_unit);
        free(basis);
        free(ms_neighbors);
        free(radial_funcs);
    }

    free(moment_values);
    free(moment_jac_rs);
    free(dedmb);
    free(dgdmb);
    free(moment_jac_cs);
}

/* ==========================================================================
 * Training mode calculation with magnetic gradients
 * ========================================================================== */
void calc_mag_train_mgrad(
    int n_atoms, int n_neighbors,
    const double *rs,
    const int *js,
    const double *ms,
    const int *itypes,
    const int *jtype,
    double scaling, double min_dist, double max_dist,
    const double *min_mag, const double *max_mag,
    int rad_basis_size,
    int mag_basis_size,
    int mag_basis_type,
    int onsite_basis_size,
    int onsite_basis_type,
    const double *min_onsite, const double *max_onsite,
    const double *radial_coeffs,
    int species_count, int radial_funcs_count,
    const double *species_coeffs,
    int alpha_moments_count,
    const int *alpha_moment_mapping,
    int n_alpha_scalar,
    const int *alpha_index_basic,
    int n_basic,
    const int *alpha_index_times,
    int n_times,
    const double *moment_coeffs,
    double *energies,
    double *rbd_values,
    double *rbd_dqdris,
    double *rbd_dqdmis,
    double *rbd_dqdeps,
    double *mbd_vatoms,
    double *mbd_dbdris,
    double *mbd_dbdmis,
    double *mbd_dbdeps,
    double *mbd_dvdcs,
    double *mbd_dgdcs,
    double *mbd_dgmdcs,
    double *mbd_dsdcs,
    double *onsite_phi,
    double *onsite_dphi,
    double *onsite_mgrad,
    int radial)
{
    int rbs = rad_basis_size;
    int mbs = mag_basis_size;
    int nrb = rbs * mbs * mbs;
    int obs = onsite_basis_size;

    /* --- Onsite energy, basis values, and gradients --- */
    double *phi = (double *)malloc(obs * sizeof(double));
    double *dphi = (double *)malloc(obs * sizeof(double));
    for (int i = 0; i < n_atoms; i++)
    {
        int itype = itypes[i];
        calc_onsite_basis(ms[i], obs, min_onsite[itype], max_onsite[itype], phi, dphi);
        energies[i] = 0.0;
        onsite_mgrad[i] = 0.0;
        for (int k = 0; k < obs; k++)
        {
            double c = species_coeffs[itype * obs + k];
            energies[i] += c * phi[k];
            onsite_phi[i * obs + k] = phi[k];
            onsite_dphi[i * obs + k] = dphi[k];
            onsite_mgrad[i] += c * dphi[k];
        }
    }
    free(phi);
    free(dphi);

    size_t jac_size = (size_t)alpha_moments_count * n_neighbors * 3;
    size_t mjac_size = (size_t)alpha_moments_count * n_neighbors;
    size_t cs_size = (size_t)n_basic * species_count * radial_funcs_count * nrb;
    double *moment_values = (double *)malloc(alpha_moments_count * sizeof(double));
    double *moment_jac_rs = (double *)malloc(jac_size * sizeof(double));
    double *moment_jac_mis = (double *)malloc(mjac_size * sizeof(double));
    double *moment_jac_mjs = (double *)malloc(mjac_size * sizeof(double));
    double *dedmb = NULL, *dgdmb = NULL, *dgmidmb = NULL, *dgmjdmb = NULL, *moment_jac_cs = NULL;
    if (radial)
    {
        dedmb = (double *)malloc(alpha_moments_count * sizeof(double));
        dgdmb = (double *)malloc(jac_size * sizeof(double));
        dgmidmb = (double *)malloc(mjac_size * sizeof(double));
        dgmjdmb = (double *)malloc(mjac_size * sizeof(double));
        moment_jac_cs = (double *)malloc(cs_size * sizeof(double));
    }

    for (int i = 0; i < n_atoms; i++)
    {
        int itype = itypes[i];
        const double *rs_i = rs + i * n_neighbors * 3;
        const int *js_i = js + i * n_neighbors;
        const int *jtype_i = jtype + i * n_neighbors;

        double *r_abs = (double *)malloc(n_neighbors * sizeof(double));
        double *r_unit = (double *)malloc(n_neighbors * 3 * sizeof(double));

        calc_distances_and_unit_vectors(n_neighbors, rs_i, r_abs, r_unit);

        double *basis = (double *)malloc(4 * nrb * n_neighbors * sizeof(double));
        double *dbdrs = basis + nrb * n_neighbors;
        double *dbdmis = dbdrs + nrb * n_neighbors;
        double *dbdmjs = dbdmis + nrb * n_neighbors;

        double *ms_neighbors = (double *)malloc(n_neighbors * sizeof(double));
        for (int k = 0; k < n_neighbors; k++)
        {
            int j = js_i[k];
            ms_neighbors[k] = (j >= 0 && j < n_atoms) ? ms[j] : 0.0;
        }

        calc_radial_and_mag_basis(
            n_neighbors,
            r_abs,
            ms_neighbors,
            rbs,
            mbs,
            mag_basis_type,
            scaling,
            min_dist,
            max_dist,
            ms[i],
            itype, jtype_i,
            min_mag,
            max_mag,
            basis,
            dbdrs,
            dbdmis,
            dbdmjs);

        if (radial)
        {
            store_mag_radial_basis_train(
                i, itype, n_atoms, n_neighbors, species_count, nrb,
                jtype_i, js_i,
                r_abs, r_unit, rs_i,
                basis, dbdrs,
                dbdmis, dbdmjs,
                rbd_values, rbd_dqdris, rbd_dqdmis, rbd_dqdeps);
        }

        double *radial_funcs = (double *)malloc(4 * radial_funcs_count * n_neighbors * sizeof(double));
        double *drf_drs = radial_funcs + radial_funcs_count * n_neighbors;
        double *drf_dmis = drf_drs + radial_funcs_count * n_neighbors;
        double *drf_dmjs = drf_dmis + radial_funcs_count * n_neighbors;

        sum_radial_basis(itype, jtype_i, n_neighbors,
                         basis, nrb,
                         radial_coeffs, species_count, radial_funcs_count,
                         radial_funcs);

        sum_radial_basis(itype, jtype_i, n_neighbors,
                         dbdrs, nrb,
                         radial_coeffs, species_count, radial_funcs_count,
                         drf_drs);

        sum_radial_basis(itype, jtype_i, n_neighbors,
                         dbdmis, nrb,
                         radial_coeffs, species_count, radial_funcs_count,
                         drf_dmis);

        sum_radial_basis(itype, jtype_i, n_neighbors,
                         dbdmjs, nrb,
                         radial_coeffs, species_count, radial_funcs_count,
                         drf_dmjs);

        memset(moment_values, 0, alpha_moments_count * sizeof(double));
        memset(moment_jac_rs, 0, jac_size * sizeof(double));
        memset(moment_jac_mis, 0, mjac_size * sizeof(double));
        memset(moment_jac_mjs, 0, mjac_size * sizeof(double));

        calc_mag_basic_moments(
            n_neighbors,
            r_abs,
            r_unit,
            radial_funcs,
            drf_drs,
            drf_dmis,
            drf_dmjs,
            alpha_index_basic,
            n_basic,
            moment_values,
            moment_jac_rs,
            moment_jac_mis,
            moment_jac_mjs);

        /* Contract + backprop first so the fused radial-coeff Jacobians below can
         * fold dedmb / dgm{i,j}dmb in on the fly. */
        contract_moments_forward(moment_values, alpha_index_times, n_times);

        contract_moment_jacobians_forward(moment_values, moment_jac_rs, alpha_index_times, n_times, n_neighbors);

        contract_mag_moment_jacobians_forward(moment_values, moment_jac_mis, moment_jac_mjs,
                                              alpha_index_times, n_times, n_neighbors);

        if (radial)
        {
            memset(dedmb, 0, alpha_moments_count * sizeof(double));
            memset(dgdmb, 0, jac_size * sizeof(double));
            memset(dgmidmb, 0, mjac_size * sizeof(double));
            memset(dgmjdmb, 0, mjac_size * sizeof(double));

            compute_dedmb_dgdmb_dgmdmb(
                n_neighbors,
                alpha_index_times,
                n_times,
                alpha_moment_mapping,
                n_alpha_scalar,
                moment_coeffs,
                moment_values,
                moment_jac_rs,
                moment_jac_mis,
                moment_jac_mjs,
                dedmb,
                dgdmb,
                dgmidmb,
                dgmjdmb);

            /* Only moment_jac_cs is materialized; the per-neighbor radial-coeff
             * Jacobians are folded in by the fused kernels below. */
            memset(moment_jac_cs, 0, cs_size * sizeof(double));

            calc_basic_moments_jac_radial_coeffs(
                n_neighbors, r_abs, r_unit, basis, dbdrs,
                alpha_index_basic, n_basic,
                species_count, jtype_i,
                radial_funcs_count, nrb,
                moment_jac_cs, NULL);

            accumulate_mbd_dvdcs(
                i,
                itype,
                n_atoms,
                n_basic,
                species_count,
                radial_funcs_count,
                nrb,
                moment_jac_cs,
                dedmb,
                mbd_dvdcs);

            accumulate_dgdcs_dsdcs_fused(
                i,
                itype,
                n_atoms,
                n_neighbors,
                js_i,
                rs_i,
                r_abs,
                r_unit,
                basis,
                dbdrs,
                alpha_index_basic,
                n_basic,
                species_count,
                jtype_i,
                radial_funcs_count,
                nrb,
                moment_jac_cs,
                dedmb,
                dgdmb,
                mbd_dgdcs,
                mbd_dsdcs);

            accumulate_dgmdcs_fused(
                i,
                itype,
                n_atoms,
                n_neighbors,
                js_i,
                r_unit,
                dbdmis,
                dbdmjs,
                alpha_index_basic,
                n_basic,
                species_count,
                jtype_i,
                radial_funcs_count,
                nrb,
                moment_jac_cs,
                dedmb,
                dgmidmb,
                dgmjdmb,
                mbd_dgmdcs);
        }

        accumulate_mbd_vatoms(
            i,
            n_atoms,
            n_alpha_scalar,
            alpha_moment_mapping,
            moment_values,
            mbd_vatoms);

        accumulate_mbd_dbdris_dbdeps(
            i,
            n_atoms,
            n_neighbors,
            js_i,
            rs_i,
            n_alpha_scalar,
            alpha_moment_mapping,
            moment_jac_rs,
            mbd_dbdris,
            mbd_dbdeps);

        accumulate_mbd_dbdmis(
            i,
            n_atoms,
            n_neighbors,
            js_i,
            n_alpha_scalar,
            alpha_moment_mapping,
            moment_jac_mis,
            moment_jac_mjs,
            mbd_dbdmis);

        for (int iamc = 0; iamc < n_alpha_scalar; iamc++)
        {
            int alpha_idx = alpha_moment_mapping[iamc];
            energies[i] += moment_coeffs[iamc] * moment_values[alpha_idx];
        }

        free(r_abs);
        free(r_unit);
        free(basis);
        free(ms_neighbors);
        free(radial_funcs);
    }

    free(moment_values);
    free(moment_jac_rs);
    free(moment_jac_mis);
    free(moment_jac_mjs);
    free(dedmb);
    free(dgdmb);
    free(dgmidmb);
    free(dgmjdmb);
    free(moment_jac_cs);
}
