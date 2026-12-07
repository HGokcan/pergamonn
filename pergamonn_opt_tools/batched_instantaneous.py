"""Batched single-point (instantaneous) energies, forces and charges with NNPs.

Two ways to use this module:

* ``compute_properties(mols, engrad_fn, ...)`` returns plain numpy arrays and
  is what ``calc_instantaneous`` uses.
* ``batched_instantaneous(in_f, device, config, model_file).run()`` keeps the
  old interface (the molecules with ``E_tot`` [Hartree], ``fmax`` [eV/A] and
  ``partial_charges`` set as SD properties). Nothing in the package calls it
  any more (``pergamonn_binding`` builds its own batches); it is kept for
  outside code. ``batched_instantatenous`` is kept as an alias of the old
  (misspelled) name.

The molecules are RDKit molecules. Open Babel (pybel) was used for the reading
and for the molecule objects until this change; every block it was used in keeps
the Open Babel version in a comment next to the RDKit one.

Models are loaded once per (model, device) and cached (pergamonn_mlip).
"""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
# Open Babel is no longer imported: the readers and the molecule objects are RDKit's,
# like everywhere else in the package. RDKit is imported inside the functions that use it,
# so importing this module stays cheap.
# from openbabel import pybel

from pergamonn_utilities.units import EV2HARTREE

from pergamonn_mlip import registry as mlip_registry
from pergamonn_mlip.engrad import EnGrad_AIMNet, EnGrad_ANI  # noqa: F401  (re-exported)
from pergamonn_mlip.engrad import load_engrad_fn as _mlip_load

MODEL_DIR = mlip_registry.model_dir()
DEFAULT_AIMNET_MODEL = 'b973c_cpcm'          # registry name of the AIMNet2-CPCM ensemble
ANI_MODEL_NAMES = ('ani2x', 'ani2x_gas', 'ani')

DEFAULT_GPU_BATCHSIZE_ATOMS = 24576


# ---------------------------------------------------------------------------
# devices
# ---------------------------------------------------------------------------
def resolve_device(device=None, gpuid=0):
    """Return a torch.device from 'cpu', 'gpu', 'cuda', 'cuda:N' or a torch.device."""
    if isinstance(device, torch.device):
        return device
    if device is None:
        return torch.device('cpu')
    name = str(device).strip().lower()
    if name in ('gpu', 'cuda'):
        name = f'cuda:{int(gpuid)}'
    return torch.device(name)


# ---------------------------------------------------------------------------
# padding (adapted from Auto3D)
# ---------------------------------------------------------------------------
def padding_coords(lists, pad_value=0.0):
    max_length = max(len(lst) for lst in lists)
    pad = (pad_value, pad_value, pad_value)
    return [list(lst) + [pad] * (max_length - len(lst)) for lst in lists]


def padding_species(lists, pad_value=-1):
    max_length = max(len(lst) for lst in lists)
    return [list(lst) + [pad_value] * (max_length - len(lst)) for lst in lists]


# ---------------------------------------------------------------------------
# model loading
# ---------------------------------------------------------------------------
def model_path(model_file):
    """Absolute path of a model file; bare names are looked up in the model folder (mlip_models/)."""
    if model_file is None:
        model_file = mlip_registry.resolve(DEFAULT_AIMNET_MODEL).members[0].file
    return model_file if os.path.isabs(model_file) else os.path.join(mlip_registry.model_dir(), model_file)


@lru_cache(maxsize=None)
def _load_neurochem(info_file, device_str):
    from torchani.models import BuiltinEnsemble
    model = BuiltinEnsemble._from_neurochem_resources(info_file, periodic_table_index=True)
    model = model.to(torch.device(device_str))
    for p in model.parameters():
        p.requires_grad_(False)
    return EnGrad_ANI(model)


def load_engrad_fn(model_file=None, device='cpu', engine='AIMNET', long_range=None):
    """Load (once) and return the energy/gradient wrapper of a model.

    model_file: a registry name ('aimnet2-2025', 'aimnet2-2025:0', 'b973c_cpcm', 'ani2x'; see
    mlip_models/registry.yaml) or a model file (.jpt / .pt; a bare file name is looked up in
    mlip_models/). engine 'ANI' with no name or an ANI name gives ANI-2x.
    long_range: (d3_cutoff A, d3_smoothing_fraction, lr_coulomb) for the aimnet2_pt models
    (pergamonn_utilities.long_range), or None for the calculator's own defaults."""
    device = resolve_device(device)
    if str(engine).upper() == 'ANI' and (model_file is None or model_file in ANI_MODEL_NAMES):
        model_file = 'ani2x'
    if model_file is not None and str(model_file).endswith('.info'):
        return _load_neurochem(str(model_file), str(device))
    return _mlip_load(DEFAULT_AIMNET_MODEL if model_file is None else model_file, device,
                      long_range)


# ---------------------------------------------------------------------------
# batched evaluation
# ---------------------------------------------------------------------------
class BatchInst:
    """Instantaneous energy, forces and charges for a padded batch of molecules.

    Args:
        engrad_fn: nn.Module, forward(coord, numbers, charge) -> (E, F, q)
        coordinates: array (B, N, 3) in Angstrom
        atomic_numbers: array (B, N)
        molecular_charge: array (B,)
        batchsize_atoms: maximum number of (padded) atoms sent to the model at once
        multiplicity: array (B,) of spin multiplicities, or None (all 1); used by open-shell
            models (aimnet2-nse) only
    """

    def __init__(self, engrad_fn, coordinates, atomic_numbers, molecular_charge,
                 batchsize_atoms=DEFAULT_GPU_BATCHSIZE_ATOMS, multiplicity=None):
        self.engrad_fn = engrad_fn
        device = next(engrad_fn.parameters()).device
        self.data = {
            'coord': torch.as_tensor(coordinates, dtype=torch.float32, device=device),
            'numbers': torch.as_tensor(atomic_numbers, dtype=torch.long, device=device),
            # charge could be non-integer in principle, but it must not be.
            'charge': torch.as_tensor(molecular_charge, dtype=torch.float32, device=device),
            'mult': torch.as_tensor(np.ones(len(molecular_charge)) if multiplicity is None
                                    else multiplicity, dtype=torch.float32, device=device),
        }
        self._natom = self.data['numbers'].shape[1]
        self.batchsize_atoms = batchsize_atoms

    def run(self):
        """Return energies [eV], forces [eV/A] and charges [e] as numpy arrays."""
        n_mol = self.data['numbers'].shape[0]
        mols_per_batch = max(1, int(self.batchsize_atoms // max(self._natom, 1)))
        e, f, q = [], [], []
        with torch.enable_grad():
            for idx in torch.arange(n_mol).split(mols_per_batch):
                keys = ('coord', 'numbers', 'charge') + (
                    ('mult',) if getattr(self.engrad_fn, 'open_shell', False) else ())
                _e, _f, _q = self.engrad_fn(*(self.data[k][idx] for k in keys))
                e.append(_e.detach())
                f.append(_f.detach())
                q.append(_q.detach())
        return (torch.cat(e).cpu().numpy(),
                torch.cat(f).cpu().numpy(),
                torch.cat(q).cpu().numpy())


SD_SUFFIXES = ('.sdf', '.sd', '.mol')


def read_molecules(path, keep_unreadable=False):
    """Read all molecules of a file as RDKit molecules, hydrogens kept, in file order.

    SDF / MOL: read one '$$$$' entry at a time (calc_optimization.read_rdkit_molecules), so a
    broken entry never takes its neighbours with it. An entry RDKit cannot read is dropped
    with a warning; with keep_unreadable it is kept as None instead.
    PDB and MOL2 are read as one molecule. XYZ is refused: it carries neither charges nor
    bonds, so the total charge of every molecule would have to come from the YAML file
    (docs/TODO_documentation.md, 'Planned: XYZ input').

    The Open Babel version read any format Open Babel knows, by extension:

        fmt = Path(path).suffix.lstrip('.').lower()
        return list(pybel.readfile(fmt, str(path)))
    """
    from rdkit import Chem
    # read_rdkit_molecules lives in calc_optimization, which imports this module at its top:
    # the import is done here, at call time, so the two modules do not import each other.
    from pergamonn_opt_tools.calc_optimization import read_rdkit_molecules

    name = os.path.basename(str(path))
    suffix = Path(path).suffix.lower()
    if suffix in SD_SUFFIXES:
        mols = read_rdkit_molecules(path)
    elif suffix == '.pdb':
        mols = [Chem.MolFromPDBFile(str(path), removeHs=False, sanitize=True)]
    elif suffix == '.mol2':
        mols = [Chem.MolFromMol2File(str(path), removeHs=False, sanitize=True)]
    elif suffix == '.xyz':
        raise ValueError(f'{name}: XYZ input is not supported yet. An XYZ file has no charges '
                         f'and no bonds, so the total charge of every molecule would have to be '
                         f'given in the YAML file')
    else:
        raise ValueError(f'{name}: {suffix!r} is not a format this package reads '
                         f'(SDF, MOL, PDB or MOL2)')
    if keep_unreadable:
        return mols
    out = []
    for i, m in enumerate(mols):
        if m is None:
            print(f'@ WARNING: molecule {i} of {name} cannot be read by RDKit '
                  f'(valence, charge or a broken entry); it is skipped', flush=True)
            continue
        out.append(m)
    return out


# ---------------------------------------------------------------------------
# what the rest of the package needs from a molecule
#
# Open Babel, for a pybel molecule:
#     len(mol.atoms)                       number of atoms
#     [a.coords for a in mol.atoms]        coordinates
#     [a.atomicnum for a in mol.atoms]     atomic numbers
#     mol.charge                           total charge
#     mol.title                            title
#     mol.data[key] = value                SD property
# ---------------------------------------------------------------------------
def mol_numbers(mol):
    """Atomic numbers, in file order."""
    return [a.GetAtomicNum() for a in mol.GetAtoms()]


def mol_coords(mol):
    """Coordinates (A), one (x, y, z) per atom, in file order."""
    return [(float(x), float(y), float(z)) for x, y, z in mol.GetConformer().GetPositions()]


def mol_charge(mol):
    """Total charge: the sum of the formal charges RDKit read from the file.

    The same quantity Open Babel's mol.charge returned, read from the same fields of the
    SDF (the 'M  CHG' lines, or the charge column of the atom block). calc_binding and the
    MM route already used Chem.GetFormalCharge, so this is what the rest of the package does.
    """
    from rdkit import Chem
    return Chem.GetFormalCharge(mol)


def mol_title(mol):
    """Title of the molecule ('_Name'), '' when the file gives none."""
    return mol.GetProp('_Name').strip() if mol.HasProp('_Name') else ''


def set_sd(mol, key, value):
    """Set an SD property. RDKit stores strings, so anything else is str()-ed."""
    mol.SetProp(str(key), value if isinstance(value, str) else str(value))


def compute_properties(mols, engrad_fn, engine='AIMNET',
                       batchsize_atoms=DEFAULT_GPU_BATCHSIZE_ATOMS, mults=None):
    """Single-point properties for a list of RDKit molecules.

    Returns a dict of per-molecule lists:
        energy_hartree (float), forces_eV_per_A (n_i x 3 array),
        fmax_eV_per_A (float), charges (n_i array; zeros for ANI)

    Open Babel version of the four arrays below:

        natoms = [len(mol.atoms) for mol in mols]
        coord  = np.array(padding_coords([[a.coords for a in m.atoms] for m in mols], 0.0),
                          dtype=np.float32)
        numbers = np.array(padding_species([[a.atomicnum for a in m.atoms] for m in mols],
                                           pad_species), dtype=np.int64)
        charge = np.array([mol.charge for mol in mols], dtype=np.float32)
    """
    natoms = [mol.GetNumAtoms() for mol in mols]
    pad_species = -1 if str(engine).upper() == 'ANI' else 0
    coord = np.array(padding_coords([mol_coords(m) for m in mols], 0.0), dtype=np.float32)
    numbers = np.array(padding_species([mol_numbers(m) for m in mols], pad_species),
                       dtype=np.int64)
    charge = np.array([mol_charge(mol) for mol in mols], dtype=np.float32)

    e, f, q = BatchInst(engrad_fn, coord, numbers, charge,
                        batchsize_atoms=batchsize_atoms, multiplicity=mults).run()

    forces = [f[i, :n] for i, n in enumerate(natoms)]
    return {
        'energy_hartree': [float(x) * EV2HARTREE for x in e],
        'forces_eV_per_A': forces,
        'fmax_eV_per_A': [float(np.linalg.norm(fi, axis=-1).max()) for fi in forces],
        'charges': [q[i, :n] for i, n in enumerate(natoms)],
    }


class batched_instantaneous:
    """Backward-compatible wrapper (used by pergamonn_binding).

    run() returns the molecules with ``E_tot`` [Hartree], ``fmax`` [eV/A] and
    ``partial_charges`` set as SD properties.
    """

    def __init__(self, in_f, device, config=None, model_file=None, calculator=None):
        self.in_f = in_f
        self.device = resolve_device(device)
        self.config = config or {}
        self.model_file = model_file
        self.calculator = calculator
        self.in_model = str(self.config.get('optimizing_engine', 'AIMNET')).upper()
        self.batchsize_atoms = self.config.get('batchsize_atoms', DEFAULT_GPU_BATCHSIZE_ATOMS)

    def _engrad_fn(self):
        if self.calculator is not None:
            # a raw torch model was given
            wrapper = EnGrad_AIMNet if self.in_model == 'AIMNET' else EnGrad_ANI
            return wrapper(self.calculator)
        return load_engrad_fn(self.model_file, self.device, self.in_model)

    def run(self):
        mols = read_molecules(self.in_f)
        props = compute_properties(mols, self._engrad_fn(), engine=self.in_model,
                                   batchsize_atoms=self.batchsize_atoms)
        for i, mol in enumerate(mols):
            # Open Babel version:
            #     mol.data['E_tot'] = props['energy_hartree'][i]
            #     mol.data['fmax'] = props['fmax_eV_per_A'][i]
            #     mol.data['partial_charges'] = props['charges'][i]
            set_sd(mol, 'E_tot', props['energy_hartree'][i])
            set_sd(mol, 'fmax', props['fmax_eV_per_A'][i])
            set_sd(mol, 'partial_charges', props['charges'][i])
        return mols


# old (misspelled) name, kept for existing imports
batched_instantatenous = batched_instantaneous
