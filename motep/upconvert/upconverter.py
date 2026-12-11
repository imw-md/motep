"""`motep upconvert`."""

from collections import defaultdict

import numpy as np

from motep.io.mlip.mtp import read_mtp, write_mtp
from motep.parallel import DummyMPIComm
from motep.potentials.mtp.data import MTPData

from .setting import load_setting_upconvert


def _merge_bound(src_bound: object, dst_bound: object, spc_dst: int) -> object:
    """Take ``src_bound``; extend a per-species one to ``spc_dst`` species.

    Added species keep a finite ``dst_bound`` and otherwise get the largest
    source bound.
    """
    if np.ndim(src_bound) == 0:
        return src_bound
    src_bound = np.asarray(src_bound, dtype=np.float64)
    dst_bound = np.asarray(dst_bound, dtype=np.float64)
    if dst_bound.size not in {1, spc_dst}:
        dst_bound = np.full(spc_dst, np.nan)
    merged = np.broadcast_to(dst_bound, spc_dst).copy()
    merged[~np.isfinite(merged)] = src_bound.max()
    merged[: src_bound.size] = src_bound
    return merged


def _init(src: MTPData, dst: MTPData) -> None:
    """Initialize MTP parameters."""
    dst.version = src.version
    dst.potential_name = src.potential_name
    dst.scaling = src.scaling
    dst.species_count = max(dst.species_count, src.species_count)
    dst.potential_tag = src.potential_tag
    dst.radial_basis.type = src.radial_basis.type
    dst.radial_basis.min = src.radial_basis.min
    dst.radial_basis.max = src.radial_basis.max
    dst.radial_funcs_count = max(dst.radial_funcs_count, src.radial_funcs_count)
    dst.radial_funcs_count = max(dst.radial_funcs_count, src.radial_funcs_count)
    spc = dst.species_count
    if hasattr(dst, "magnetic_basis") and hasattr(src, "magnetic_basis"):
        dst.magnetic_basis.type = src.magnetic_basis.type
        dst.magnetic_basis.max = _merge_bound(
            src.magnetic_basis.max,
            dst.magnetic_basis.max,
            spc,
        )
    if hasattr(dst, "onsite_basis") and hasattr(src, "onsite_basis"):
        src_ob, dst_ob = src.onsite_basis, dst.onsite_basis
        if src_ob.size > 1:
            dst_ob.type = src_ob.type
            dst_ob.size = max(dst_ob.size, src_ob.size)
            dst_ob.max = _merge_bound(src_ob.max, dst_ob.max, spc)
    rfc = dst.radial_funcs_count
    rbs = dst.radial_basis.size
    mbs = dst.magnetic_basis.size if hasattr(dst, "magnetic_basis") else None
    rc_shape = (
        (spc, spc, rfc, rbs, mbs, mbs) if mbs is not None else (spc, spc, rfc, rbs)
    )
    dst.radial_coeffs = np.zeros(rc_shape)
    obs = dst.onsite_basis.size if hasattr(dst, "onsite_basis") else None
    sc_shape = (dst.species_count,) if obs is None else (dst.species_count, obs)
    dst.species_coeffs = np.zeros(sc_shape)
    dst.moment_coeffs = np.zeros(dst.alpha_scalar_moments)


def _copy_radial_coeffs(src: MTPData, dst: MTPData, *, scale: float = 1.0) -> None:
    spc = src.species_count
    rfc = src.radial_funcs_count

    srcrcs = src.radial_coeffs
    dstrcs = dst.radial_coeffs
    if hasattr(src, "magnetic_basis"):
        _, _, _, rbs_src, mbs_src, _ = srcrcs.shape
        nslots_src = mbs_src * mbs_src

        if src.magnetic_basis.type in {"BChebyshevEven", "ChebyshevEven"}:
            # BChebyshevEven enumerates basis pairs by anti-diagonal (even total
            # order ascending).  Slot k encodes the same (T_{i1}, T_{i2}) pair for
            # any mbs, so the slot index — not the 6D (m,n) position — is the
            # stable identifier across mbs changes.  Copy in flat-slot space.
            src_flat = srcrcs.reshape(spc, spc, rfc, rbs_src, nslots_src)
            dst_flat = dstrcs.reshape(*dstrcs.shape[:4], -1)
            dst_flat[:spc, :spc, :rfc, :rbs_src, :nslots_src] = src_flat
            dst_flat[spc:, :spc, :rfc, :rbs_src, :nslots_src] = (
                scale * src_flat.mean(axis=0)[None]
            )
            dst_flat[:spc, spc:, :rfc, :rbs_src, :nslots_src] = (
                scale * src_flat.mean(axis=1)[:, None]
            )
            dst_flat[:spc, :spc, rfc:, :rbs_src, :nslots_src] = (
                scale * src_flat.mean(axis=2)[:, :, None]
            )
        else:
            # BChebyshev: (m, n) directly indexes T_m x T_n, stable across mbs.
            # 6D slice embedding is correct.
            sl = np.s_[:spc, :spc, :rfc, :rbs_src, :mbs_src, :mbs_src]
            dstrcs[sl] = srcrcs
            dstrcs[spc:, :spc, :rfc, :rbs_src, :mbs_src, :mbs_src] = (
                scale * srcrcs.mean(axis=0)[None]
            )
            dstrcs[:spc, spc:, :rfc, :rbs_src, :mbs_src, :mbs_src] = (
                scale * srcrcs.mean(axis=1)[:, None]
            )
            dstrcs[:spc, :spc, rfc:, :rbs_src, :mbs_src, :mbs_src] = (
                scale * srcrcs.mean(axis=2)[:, :, None]
            )
    else:
        # Non-magnetic: last dimension is rbs only, flat copy is correct.
        nrb = src.radial_basis.size
        dstrcs[:spc, :spc, :rfc, :nrb] = srcrcs

        # Zeros in both radial_coeffs and moment_coeffs may be troublesome during
        # training. Therefore, new radial parts are initialized by the average of
        # the old ones.

        dstrcs[spc:, :spc, :rfc, :nrb] = scale * srcrcs.mean(axis=0)[None, :, :, :]
        dstrcs[:spc, spc:, :rfc, :nrb] = scale * srcrcs.mean(axis=1)[:, None, :, :]
        dstrcs[:spc, :spc, rfc:, :nrb] = scale * srcrcs.mean(axis=2)[:, :, None, :]


_NDIM_2D = 2


def _copy_species_coeffs(src: MTPData, dst: MTPData) -> None:
    spc = src.species_count
    if src.species_coeffs.ndim == _NDIM_2D:
        obs_src = src.species_coeffs.shape[1]
        dst.species_coeffs[:spc, :obs_src] = src.species_coeffs[:spc]
    else:
        dst.species_coeffs[:spc] = src.species_coeffs[:spc]


def _copy_moment_coeffs(src: MTPData, dst: MTPData) -> None:
    mapping = _get_mapping(src, dst)

    for m0, m1 in enumerate(mapping):
        if m0 not in src.alpha_moment_mapping:
            continue
        if m1 not in dst.alpha_moment_mapping:
            continue
        i0 = np.where(m0 == src.alpha_moment_mapping)[0][0]
        i1 = np.where(m1 == dst.alpha_moment_mapping)[0][0]
        dst.moment_coeffs[i1] = src.moment_coeffs[i0]


def _init_mapping(pot0: MTPData) -> np.ndarray:
    if pot0.alpha_index_times_count == 0:
        m = pot0.alpha_index_basic_count
    else:
        m = max(pot0.alpha_index_times[:, -1]) + 1
    # initialize with the max negative value to raise an error whenever not updated
    return np.full(m, np.iinfo(np.int32).min, dtype=np.int32)


def _get_contractions(pot: MTPData) -> dict[str, np.ndarray]:
    contractions = defaultdict(list)
    for aib in pot.alpha_index_times:
        contractions[aib[3]].append(aib[[0, 1, 2]])
    return {k: np.array(v) for k, v in contractions.items()}


def _get_mapping(src: MTPData, dst: MTPData) -> np.ndarray:
    mapping = _init_mapping(src)

    # mapping of alpha_index_basic
    for i0, aib0 in enumerate(src.alpha_index_basic):
        for i1, aib1 in enumerate(dst.alpha_index_basic):
            if np.all(aib0 == aib1):
                if mapping[i0] != np.iinfo(np.int32).min:
                    raise RuntimeError
                mapping[i0] = i1
                break
        else:
            raise RuntimeError(aib0)

    def _map_contraction(v: np.ndarray) -> np.ndarray:
        v_mapped = np.full_like(v, np.iinfo(np.int32).min)
        v_mapped[:, 0] = mapping[v[:, 0]]
        v_mapped[:, 1] = mapping[v[:, 1]]
        v_mapped[:, 2] = v[:, 2]
        return v_mapped

    def _sort(v: np.ndarray) -> np.ndarray:
        return v[np.lexsort((v[:, 0], v[:, 1]))]

    # mapping of alpha_index_times
    src_contractions = _get_contractions(src)
    dst_contractions = _get_contractions(dst)
    for k0, v0 in src_contractions.items():
        v0_mapped = _map_contraction(v0)
        v0_mapped_sorted = _sort(v0_mapped)
        for k1, v1 in dst_contractions.items():
            v1_sorted = _sort(v1)
            if np.array_equal(v0_mapped_sorted, v1_sorted):
                mapping[k0] = k1
                break
        else:
            raise RuntimeError(k0, v0)

    return mapping


def upconvert(src: MTPData, dst: MTPData, *, scale: float = 1.0) -> None:
    """Upconvert."""
    _init(src, dst)
    _copy_radial_coeffs(src, dst, scale=scale)
    _copy_species_coeffs(src, dst)
    _copy_moment_coeffs(src, dst)


def upconvert_from_setting(filename_setting: str, comm: DummyMPIComm) -> None:
    """Upconvert."""
    setting = load_setting_upconvert(filename_setting)

    src = read_mtp(setting.potentials.trained)
    dst = read_mtp(setting.potentials.initial)

    upconvert(src, dst, scale=setting.new_coeffs_scale)

    if comm.rank == 0:
        write_mtp(setting.potentials.final, dst)
