"""Unit conversions of PERGAMONN: the one place a conversion factor is defined.

Every module imports from here instead of writing a number: so a factor appears once, and a
typo cannot sit in one file while the rest of the package is right (test/units/test_units.sh
compares these values with ase.units and scipy.constants).

Values: CODATA 2018, hard-coded on purpose. ase.units and scipy.constants follow whichever
CODATA edition that version adopted (scipy moved to CODATA 2022), so energies would shift in
the last digits when a dependency is upgraded; fixed numbers keep a result reproducible.

Units inside PERGAMONN
    coordinates     angstrom          (RDKit, SDF, PDB, the NNP wrappers, the optimizers)
    model energies  eV                (what pergamonn_mlip.engrad returns)
    model forces    eV/angstrom
    reported        hartree, and kcal/mol for differences (the results files)
    MM step         kJ/mol, kJ/mol/nm (OpenMM's own units, through openmm.unit)
A model that wants bohr or returns hartree is converted in its wrapper
(pergamonn_mlip/engrad.py, from the `units:` block of mlip_models/registry.yaml), so
everything above the wrapper stays angstrom and eV. The factors for that are below.
"""

# energy -------------------------------------------------------------------------------------
HARTREE2EV = 27.211386245988           # eV per hartree
EV2HARTREE = 1.0 / HARTREE2EV

HARTREE2KCAL = 627.5094740631          # kcal/mol per hartree
KCAL2HARTREE = 1.0 / HARTREE2KCAL

EV2KCAL = HARTREE2KCAL / HARTREE2EV    # ~23.0605 kcal/mol per eV
KCAL2EV = 1.0 / EV2KCAL

KJ2KCAL = 1.0 / 4.184                  # kcal per kJ (the thermochemical calorie, exactly 4.184 J)
KCAL2KJ = 4.184
KJ2HARTREE = KJ2KCAL * KCAL2HARTREE    # the MM step reports kJ/mol (OpenMM)
HARTREE2KJ = 1.0 / KJ2HARTREE

# length -------------------------------------------------------------------------------------
NM2ANGSTROM = 10.0                     # OpenMM positions are in nm
ANGSTROM2NM = 0.1

BOHR2ANGSTROM = 0.529177210903         # CODATA 2018 Bohr radius
ANGSTROM2BOHR = 1.0 / BOHR2ANGSTROM

# gradients ----------------------------------------------------------------------------------
# a model in atomic units returns hartree/bohr; the optimizers work in eV/angstrom
HARTREE_PER_BOHR2EV_PER_ANGSTROM = HARTREE2EV / BOHR2ANGSTROM
EV_PER_ANGSTROM2HARTREE_PER_BOHR = 1.0 / HARTREE_PER_BOHR2EV_PER_ANGSTROM

# the model units engrad.py understands (the `units:` block of the registry)
LENGTH_UNITS = {'angstrom': 1.0, 'bohr': BOHR2ANGSTROM}      # -> angstrom
ENERGY_UNITS = {'ev': 1.0, 'hartree': HARTREE2EV}            # -> eV
