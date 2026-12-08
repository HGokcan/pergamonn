"""Partial charges of small molecules (ligands, cofactors) for the MM force field.

The methods are tried in order; the first that works is used (default: NAGL, then AM1-BCC):
  nagl     OpenFF NAGL graph neural network trained on AM1-BCC charges (openff-nagl and
           openff-nagl-models); fast, no quantum chemistry, independent of the conformer
  am1bcc   AM1-BCC with AmberTools (antechamber / sqm) on the input conformer
  any other OpenFF partial_charge_method (e.g. gasteiger, mmff94) is passed to the OpenFF
  toolkit as it is
The method used and the failures are reported, so a run never switches method silently.
"""
from functools import lru_cache

DEFAULT_METHODS = ('nagl', 'am1bcc')


@lru_cache(maxsize=1)
def nagl_model():
    """Name of the newest AM1-BCC model of openff-nagl-models."""
    from openff.nagl_models import list_available_nagl_models
    names = sorted(str(p).split('/')[-1] for p in list_available_nagl_models() if 'am1bcc' in str(p))
    if not names:
        raise RuntimeError('openff-nagl-models has no AM1-BCC model')
    final = [n for n in names if not any(t in n.split('am1bcc')[-1] for t in ('rc', 'alpha', 'beta'))]
    return (final or names)[-1]


def assign_charges(molecule, methods=DEFAULT_METHODS):
    """Set molecule.partial_charges (an OpenFF Molecule with one conformer) with the first
    method that works. Returns (method used, [(method, error text) of the failures])."""
    failed = []
    for m in methods:
        m = str(m).strip().lower()
        try:
            if m == 'nagl':
                from openff.toolkit.utils.nagl_wrapper import NAGLToolkitWrapper
                name = nagl_model()
                molecule.assign_partial_charges(name, toolkit_registry=NAGLToolkitWrapper())
                used = f'nagl ({name})'
            elif m == 'am1bcc':
                from openff.toolkit.utils.toolkits import AmberToolsToolkitWrapper
                molecule.assign_partial_charges('am1bcc', toolkit_registry=AmberToolsToolkitWrapper(),
                                                use_conformers=molecule.conformers)
                used = 'am1bcc (antechamber / sqm)'
            else:
                molecule.assign_partial_charges(m)
                used = m
        except Exception as err:                         # noqa: BLE001 (reported, next method)
            failed.append((m, f'{type(err).__name__}: {str(err).splitlines()[0] if str(err) else ""}'))
            continue
        q = molecule.partial_charges.m_as('elementary_charge')
        total = round(float(q.sum()), 3)
        if abs(total - molecule.total_charge.m_as('elementary_charge')) > 1e-2:
            failed.append((m, f'charges sum to {total}, formal charge is '
                              f'{molecule.total_charge.m_as("elementary_charge")}'))
            continue
        return used, failed
    raise RuntimeError('no charge method worked: ' + '; '.join(f'{m}: {e}' for m, e in failed))
