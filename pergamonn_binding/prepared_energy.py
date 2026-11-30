"""Single-point energies on an already prepared, nonperiodic pocket and ligand."""

import numpy as np

from pergamonn_mlip import registry
from pergamonn_mlip.engrad import _load_file, element_errors, load_engrad_fn
from pergamonn_utilities.units import HARTREE2KCAL


# Effectively all pairs for finite molecular pockets; the backend expects a finite
# distance in angstrom, not infinity. This setting is never used with periodic images.
FULL_D3_CUTOFF_A = 1_000_000.0


def make_gas(gas_key, device, d3_range='default'):
    """Return the stock gas evaluator or an isolated, paper-compatible AIMNet2(2025) member.

    Do not reconfigure load_engrad_fn's cached wrapper: it may also be held by an
    ensemble, or reused by a later calculation in the same Python process.
    """
    if d3_range == 'default':
        return load_engrad_fn(gas_key, device)
    if d3_range != 'full':
        raise ValueError("gas_d3_range must be 'default' or 'full'")
    spec = registry.resolve(gas_key)
    if spec.name != 'aimnet2-2025' or spec.engine != 'aimnet2_pt' or spec.member_no is None:
        raise ValueError("full gas D3 requires a single aimnet2-2025 member (ensemble: false)")
    path, = registry.ensure_files(spec)
    gas = _load_file(path, device, spec=spec, elements=spec.elements)
    if getattr(gas.calc, 'external_dftd3', None) is None:
        raise ValueError(f'{gas_key} has no configurable external D3 module')
    gas.calc.set_lrcoulomb_method('simple')
    gas.calc.set_dftd3_cutoff(cutoff=FULL_D3_CUTOFF_A, smoothing_fraction=0.0)
    return gas


def _check_species(fn, systems):
    errors = element_errors(fn, [list(z) for z, _, _ in systems],
                            charges=[q for _, _, q in systems],
                            mults=[1] * len(systems))
    if any(errors):
        raise ValueError('; '.join(dict.fromkeys(error for error in errors if error)))


def _component(out, name, hartree):
    out[name + '_hartrees'] = hartree
    out[name + '_kcal'] = hartree * HARTREE2KCAL


def evaluate(p, bound, local, gas, cpcm, batchsize_atoms):
    """Evaluate P/L2[/L3] at supplied coordinates; local=None requests interaction only.

    Each system is (atomic numbers, Cartesian coordinates in angstrom, net charge).
    P must already include all atoms of the intended pocket in L2's coordinate frame.
    """
    # binding uses make_gas as well; import the existing batching implementation here
    # to keep the model factory independent of binding's preparation driver.
    from pergamonn_binding.calc_binding import single_points

    zp, xp, qp = p
    zl, xl, ql = bound
    complex_ = (np.concatenate((zp, zl)), np.concatenate((xp, xl)), qp + ql)
    gas_systems = [complex_, p, bound]
    if local is not None and (cpcm is None or ql != local[2] or not np.array_equal(zl, local[0])):
        raise ValueError('a full score requires CPCM and matching bound and local ligand atoms and charge')
    if batchsize_atoms <= 0:
        raise ValueError('batchsize_atoms must be positive')
    _check_species(gas, gas_systems)
    if local is not None:
        _check_species(cpcm, [bound, local])

    epl, ep, el = single_points(gas, gas_systems, batchsize_atoms)
    out = {'E_PL_gas_hartrees': epl, 'E_P_gas_hartrees': ep, 'E_L_gas_hartrees': el}
    interaction = epl - ep - el
    _component(out, 'E_interaction_gas', interaction)
    if local is not None:
        eb, er = single_points(cpcm, [bound, local], batchsize_atoms)
        out.update(E_L_cpcm_hartrees=eb, E_L_local_min_cpcm_hartrees=er)
        desolv, strain = el - eb, eb - er
        _component(out, 'E_desolvation', desolv)
        _component(out, 'E_conformation', strain)
        _component(out, 'E_binding_proxy', interaction + desolv + strain)
    if not all(np.isfinite(v) for v in out.values()):
        raise ValueError('non-finite prepared-structure energy')
    return out
