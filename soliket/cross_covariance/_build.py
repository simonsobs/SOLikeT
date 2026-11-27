"""Extract kernel inputs from a model and assemble cross-covariance blocks.

This is the convenience layer: it pulls fsky, the fiducial cosmology/accuracy,
the CMB bandpower windows and the kappa-side binning from a likelihood/Session,
runs :func:`camb_lensing_derivatives`, and calls the pure kernels. The physics
lives in ``_kernels``; this module only does the wiring.
"""

import ast

import numpy as np

from ._derivatives import camb_lensing_derivatives
from ._kernels import (
    cmb_lensing_block,
    cmb_lss_block,
    lensing_induced_block,
    lensing_lss_block,
)


def _cosmo_camb_kwargs(cosmo):
    """Map a SACC-metadata cosmology dict to ``camb.set_params`` keywords."""
    return {
        "cosmomc_theta": cosmo["cosmomc_theta"],
        "As": 1e-10 * np.exp(cosmo["logA"]),
        "ombh2": cosmo["ombh2"],
        "omch2": cosmo["omch2"],
        "ns": cosmo["ns"],
        "Alens": cosmo["Alens"],
        "tau": cosmo["tau"],
    }


# spec_meta polarisation -> CAMB lensed-Cl derivative row (TT=0, EE=1, BB=2, TE=3).
_POL_TO_CAMB = {"tt": 0, "ee": 1, "bb": 2, "te": 3}


def cmb_combs_from_spec_meta(spec_meta):
    """Per spectrum, the ``(ind_camb, support, weight)`` triple, in MFLike's own
    data-vector (auto-covariance) order.

    Driven by ``mflike.spec_meta`` -- the *same* per-spectrum windows and ordering
    MFLike uses to build its auto-covariance (and the smooth-data binner) -- so a
    cross-covariance block built from these is aligned with the auto-covariance
    **by construction**: no reliance on the SACC's tracer-combination order, robust
    to a reordered cov_Bbl file or TE/ET symmetrization (the lensed-Cl derivative is
    per spectrum type, so the TE window is the right row even when ET is folded in).
    The rows are already scale-cut, so no further trimming is needed.
    """
    return [
        (_POL_TO_CAMB[m["pol"]], np.asarray(m["bpw"].values), m["bpw"].weight.T)
        for m in spec_meta
    ]


def cmb_ids_from_spec_meta(spec_meta):
    """Bandpower ids of the rows built from :func:`cmb_combs_from_spec_meta`, in the
    vocabulary of :func:`soliket.gaussian.gaussian.bandpower_ids` for MFLike."""
    return [
        (m["pol"], bool(m["hasYX_xsp"]), (m["t1"], m["t2"]), float(leff))
        for m in spec_meta
        for leff in np.asarray(m["leff"])
    ]


def cmb_lensing_crosscov(
    mflike_sacc,
    lensing,
    combs,
    *,
    fsky=None,
    cosmo=None,
    accuracy=None,
    lmax=None,
    derivatives=None,
):
    """Compute the CMB-primary x CMB-lensing cross-covariance block.

    Low-level entry point. ``mflike_sacc`` is the MFLike SACC (with covariance
    metadata); ``lensing`` is an evaluated ``LensingLikelihood``. ``combs`` are the
    per-spectrum ``(ind_camb, support, weight)`` triples for the CMB rows -- build
    them with :func:`cmb_combs_from_spec_meta`, which keeps the block rows in
    MFLike's own data-vector order. ``fsky``, ``cosmo``, ``accuracy`` and ``lmax``
    default to the values stored in the MFLike SACC metadata and may be overridden.
    ``derivatives`` optionally supplies a precomputed ``camb_lensing_derivatives``
    bundle (see :func:`camb_lensing_derivatives_from_sacc`) so a joint covariance
    shares one CAMB run across blocks; when omitted it is computed here.
    """
    fsky = _resolve_fsky(mflike_sacc.metadata, fsky)
    _, clp, dCllens = _derivatives(
        mflike_sacc.metadata, cosmo, accuracy, lmax, derivatives
    )

    lmax_kk = lensing.binning_matrix.shape[1]
    cl_kk = np.pi / 2 * lensing.provider.get_Cl(ell_factor=True)["pp"][:lmax_kk]
    return cmb_lensing_block(dCllens, clp, cl_kk, fsky, combs, lensing.binning_matrix)


def _metadata(md, key):
    """A value of the MFLike SACC metadata, with a clear error if it is missing."""
    if key not in md:
        raise KeyError(
            f"MFLike SACC metadata has no {key!r}; pass the corresponding "
            "argument to the cross-covariance call explicitly."
        )
    return md[key]


def _resolve_fsky(md, fsky):
    """fsky, from the MFLike SACC metadata if not given."""
    if fsky is None:
        fsky = float(_metadata(md, "f_sky_LAT"))
    return fsky


def _resolve_camb_inputs(md, cosmo, accuracy, lmax):
    """CAMB's cosmo/accuracy/lmax, from the MFLike SACC metadata where not given."""
    if accuracy is None:
        accuracy = ast.literal_eval(_metadata(md, "accuracy_params"))
    if lmax is None:
        lmax = int(_metadata(md, "lmax")) + 1
    if cosmo is None:
        cosmo = _cosmo_camb_kwargs(ast.literal_eval(_metadata(md, "cosmo_params")))
    return cosmo, accuracy, lmax


def _derivatives(md, cosmo, accuracy, lmax, derivatives):
    """The given CAMB derivative bundle, or else one computed here.

    The CAMB inputs are only read from the metadata when the bundle is computed.
    """
    if derivatives is not None:
        return derivatives
    cosmo, accuracy, lmax = _resolve_camb_inputs(md, cosmo, accuracy, lmax)
    return camb_lensing_derivatives(cosmo, accuracy, lmax)


def camb_lensing_derivatives_from_sacc(
    mflike_sacc, *, cosmo=None, accuracy=None, lmax=None
):
    """CAMB lensed-Cl derivative bundle for an MFLike SACC, computed once.

    Resolves ``cosmo``/``accuracy``/``lmax`` from the MFLike SACC metadata (each
    overridable) and runs CAMB a single time. Pass the returned ``(cls, clp,
    dCllens)`` bundle as ``derivatives=`` to :func:`cmb_lensing_crosscov`,
    :func:`lensing_induced_cov` and :func:`cmb_lss_crosscov` so a joint
    covariance shares one CAMB run instead of recomputing the (expensive)
    derivative per block.
    """
    return _derivatives(mflike_sacc.metadata, cosmo, accuracy, lmax, None)


def lensing_induced_cov(
    mflike_sacc,
    combs,
    *,
    fsky=None,
    cosmo=None,
    accuracy=None,
    lmax=None,
    derivatives=None,
):
    """Compute the lensing-induced covariance within the MFLike CMB block.

    Low-level entry point mirroring :func:`cmb_lensing_crosscov`; ``combs`` are the
    per-spectrum triples (see :func:`cmb_combs_from_spec_meta`), and ``fsky``,
    ``cosmo``, ``accuracy`` and ``lmax`` default to the MFLike SACC metadata.
    ``derivatives`` optionally supplies a precomputed ``camb_lensing_derivatives``
    bundle to share one CAMB run across blocks. Returns the symmetric
    ``(n_cmb_data, n_cmb_data)`` matrix.
    """
    fsky = _resolve_fsky(mflike_sacc.metadata, fsky)
    _, _, dCllens = _derivatives(mflike_sacc.metadata, cosmo, accuracy, lmax, derivatives)
    return lensing_induced_block(dCllens, fsky, combs)


def lss_kappa_limber(lss_like, params_values):
    """Unbinned LSS x kappa spectra (shear or galaxy x kappa) and bandpower windows,
    per tracer pair of the likelihood.

    Thin wrapper over the likelihood's own theory: ``get_unbinned_theory`` returns
    the Limber spectra (including IA, redshift- and multiplicative-bias nuisance
    handling) and ``get_binning`` the bandpower windows. Returns
    ``(cl_unbinned_list, w_bins_list)``.
    """
    cl_unbinned_list = lss_like.get_unbinned_theory(**params_values)
    tracer_combs = lss_like.sacc_data.get_tracer_combinations()
    w_bins_list = [lss_like.get_binning(comb)[1] for comb in tracer_combs]
    return cl_unbinned_list, w_bins_list


def cmb_lss_crosscov(
    mflike_sacc,
    lss_like,
    params_values,
    combs,
    *,
    fsky=None,
    cosmo=None,
    accuracy=None,
    lmax=None,
    derivatives=None,
):
    """Compute the CMB-primary x LSS x kappa cross-covariance block.

    ``lss_like`` is an evaluated LSS x kappa likelihood: shear x kappa or galaxy x
    kappa (``ShearKappaLikelihood``, ``GalaxyKappaLikelihood``). Low-level entry
    point; ``fsky``/``cosmo``/``accuracy``/``lmax`` default to the MFLike SACC
    metadata. ``params_values`` are the nuisance parameters the LSS Limber spectra
    depend on. ``combs`` are the per-spectrum triples for the CMB
    (row) side -- see :func:`cmb_combs_from_spec_meta`. ``derivatives`` optionally
    supplies a precomputed ``camb_lensing_derivatives`` bundle to share one CAMB run
    across blocks.
    """
    fsky = _resolve_fsky(mflike_sacc.metadata, fsky)
    _, clp, dCllens = _derivatives(
        mflike_sacc.metadata, cosmo, accuracy, lmax, derivatives
    )
    spectra, windows = _lss_spectra_from_ell_zero(lss_like, params_values)
    n_ell = max(window.shape[1] for window in windows)
    if n_ell > dCllens.shape[1]:
        raise ValueError(
            f"The LSS windows reach ell = {n_ell - 1}, beyond the CAMB lmax of the "
            f"lensing derivatives ({dCllens.shape[1] - 1}): pass a larger lmax."
        )
    return cmb_lss_block(dCllens, clp, spectra, windows, fsky, combs)


def lensing_lss_crosscov(lensing, lss_like, params_values, kappa_noise, *, fsky):
    """Compute the CMB-lensing x LSS x kappa cross-covariance block.

    ``lensing`` and ``lss_like`` (shear x kappa or galaxy x kappa) are evaluated
    likelihoods measured on the same kappa map; ``params_values`` are the nuisance
    parameters of ``lss_like``. ``kappa_noise`` is the reconstruction noise power
    N_L^kk from L = 0. Returns an array of shape ``(n_kk_bins, n_lss_bins)``, in the
    two likelihoods' data order.
    """
    ells, window = lensing.get_binning(lensing.tracer_comb)
    kk_binning = _window_from_ell_zero(ells, window)

    spectra, windows = _lss_spectra_from_ell_zero(lss_like, params_values)
    n_ell = max([kk_binning.shape[1]] + [window.shape[1] for window in windows])
    if len(kappa_noise) < n_ell:
        raise ValueError(
            f"kappa_noise has {len(kappa_noise)} multipoles, {n_ell} are needed."
        )
    cl_kk = np.pi / 2 * lensing.provider.get_Cl(ell_factor=True)["pp"][:n_ell]
    cl_kk_total = cl_kk + np.asarray(kappa_noise)[:n_ell]
    return lensing_lss_block(cl_kk_total, spectra, windows, fsky, kk_binning)


def _window_from_ell_zero(ells, window):
    """Window matrix on the multipoles 0, 1, ..., max(ells), zero outside ells."""
    full = np.zeros((window.shape[0], int(np.max(ells)) + 1))
    full[:, np.asarray(ells, dtype=int)] = window
    return full


def _lss_spectra_from_ell_zero(lss_like, params_values):
    """Unbinned spectra and windows of an LSS likelihood, from ell = 0.

    The likelihood computes its spectra only on the multipoles its windows span;
    the kernels index spectra and windows by multipole from 0.
    """
    cl_list, w_list = lss_kappa_limber(lss_like, params_values)
    tracer_combs = lss_like.sacc_data.get_tracer_combinations()
    spectra, windows = [], []
    for tracer_comb, cl, window in zip(tracer_combs, cl_list, w_list):
        ells = np.asarray(lss_like.get_binning(tracer_comb)[0], dtype=int)
        window = _window_from_ell_zero(ells, window)
        spectrum = np.zeros(window.shape[1])
        spectrum[ells] = cl
        spectra.append(spectrum)
        windows.append(window)
    return spectra, windows


# Former names, from when only shear x kappa was considered.
shear_kappa_limber = lss_kappa_limber
shear_kappa_crosscov = cmb_lss_crosscov
