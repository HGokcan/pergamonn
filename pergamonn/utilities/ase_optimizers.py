"""The ASE optimizer used wherever PERGAMONN runs ASE (``engine: ase``).

One setting, ``ase_optimizer``, selects it, and it applies to every ASE optimization of the
run — a molecule, a restrained ligand, or a pocket with frozen atoms:

    lbfgs   ase.optimize.LBFGS (the default): limited-memory BFGS, cheap per step and the
            usual choice for a drug-like molecule or a pocket of a few thousand atoms.
    bfgs    ase.optimize.BFGS: the full Hessian, more memory and more work per step (it grows
            with the number of atoms squared), but often fewer steps on a small, stiff system.

Both are ASE's own implementations and both converge on fmax. The batched engines (FIRE, the
default of every calculation type) are not affected by this setting.
"""
ASE_OPTIMIZERS = ('lbfgs', 'bfgs')
DEFAULT_ASE_OPTIMIZER = 'lbfgs'


def check_ase_optimizer(value, err=ValueError):
    """Normalized setting value ('lbfgs' | 'bfgs'), without importing ASE."""
    key = str(value).strip().lower().replace('-', '')
    if key not in ASE_OPTIMIZERS:
        raise err(f"ase_optimizer must be one of {', '.join(ASE_OPTIMIZERS)}, got {value!r}")
    return key


def ase_optimizer(value):
    """(class, name) of the ASE optimizer to use. Imports ASE, so call it where ASE is used."""
    name = check_ase_optimizer(value)
    if name == 'bfgs':
        from ase.optimize import BFGS
        return BFGS, 'BFGS'
    from ase.optimize import LBFGS
    return LBFGS, 'LBFGS'
