"""PERGAMONN MM tools (OpenMM only): protein-ligand complex set-up and minimization."""
import logging

# Library chatter of the MM step, dropped unless mm_verbose is set (see set_verbosity below).
# These loggers say nothing about the result; what matters (charge method, template generator,
# energies, RMSDs) is printed by PERGAMONN itself and kept in the results.
QUIET_LOGGERS = (
    # "Could not find property in lookup table": NAGL looks for a precomputed charge lookup
    # table first; without one it runs the GNN, which is the normal path here
    'openff.nagl.nn._models',
    # "Generating a residue template for <SMILES> using gaff-2.11": one line per ligand and
    # cofactor as it is parameterized
    'openmmforcefields.generators.template_generators',
)
# "Redefining '[electric_potential]'": openff-units adds its definitions to pint's registry
PINT_REDEFINE = "Redefining '["


class _NoOpenEyeLicenseNotice(logging.Filter):
    """The OpenFF toolkit checks every toolkit it knows when it is imported and logs a warning
    when OpenEye is installed (it is in environment.yml, for the optional OMEGA / OpenEye rotor
    options) but not licensed. The MM step never uses OpenEye (RDKit, NAGL and AmberTools do the
    work), so only that notice is dropped; every other OpenFF warning is kept."""

    def filter(self, record):
        return 'OpenEye Toolkits are found to be installed but not licensed' not in record.getMessage()


class _NoPintRedefinition(logging.Filter):
    """openff-units redefines a few pint units when it is imported; nothing else of pint is
    dropped."""

    def filter(self, record):
        return PINT_REDEFINE not in record.getMessage()


_PINT_FILTER = _NoPintRedefinition()


def set_verbosity(verbose=False):
    """verbose False (default): the library chatter above is dropped. True: it is let through,
    for debugging a parameterization or a charge assignment. Called by --calc binding
    (mm_verbose) and applied at import, so the filters are in place before OpenFF is imported."""
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.INFO if verbose else logging.WARNING)
    pint = logging.getLogger('pint.util')
    pint.removeFilter(_PINT_FILTER)
    if not verbose:
        pint.addFilter(_PINT_FILTER)


logging.getLogger('openff.toolkit.utils.toolkit_registry').addFilter(_NoOpenEyeLicenseNotice())
set_verbosity(False)
