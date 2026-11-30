"""Energy / force / charge wrappers for all MLIPs, with one interface:

    forward(coord (B, N, 3) float32 A, numbers (B, N) long, charge (B,), mult (B,) or None) ->
        (E (B,) float64 eV, F (B, N, 3) eV/A, q (B, N) e)

mult (spin multiplicity) is used by open-shell models (AIMNet2-NSE) only; None = 1 (singlet).

Padding atoms have numbers <= 0 (0 for AIMNet2, -1 for ANI); they get zero forces and charges.
Every wrapper has `elements` (set of supported atomic numbers, or None if unknown),
`open_shell` (True if it uses the multiplicity) and `spec` (the registry ModelSpec, or None for a
model loaded from a path).

    load_engrad_fn('aimnet2-2025', device)      ensemble: mean of the 4 .pt members
    load_engrad_fn('aimnet2-2025:0', device)    member 0
    load_engrad_fn('b973c_cpcm', device)        AIMNet2-CPCM (.jpt)
    load_engrad_fn('ani2x', device)             ANI-2x
    load_engrad_fn('mace-off24', device)        MACE (engrad_mace.py, needs mace-torch)
    load_engrad_fn('/path/model.jpt', device)   a file (.jpt or .pt) outside the registry
"""
import os
from functools import lru_cache

import torch
from torch import nn

from pergamonn_mlip import registry as reg
from pergamonn_utilities.units import ENERGY_UNITS, HARTREE2EV, LENGTH_UNITS

ANI2X_ELEMENTS = frozenset((1, 6, 7, 8, 9, 16, 17))

# Long-range terms of the aimnet2_pt models: the .pt file holds neither, aimnet's
# AIMNet2Calculator adds them from the model metadata. Its own defaults are a DFT-D3 cutoff of
# 15 A with smoothing_fraction 0.2 (dispersion full below 12 A, tapered 12-15 A, zero beyond)
# and Coulomb 'simple' (every pair) without periodic boundaries. FULL_D3_CUTOFF is "no cutoff":
# larger than any system PERGAMONN sends, and finite so that cutoff * (1 - fraction) stays a
# number. See pergamonn_utilities.long_range for the settings that choose between them.
FULL_D3_CUTOFF = 1.0e6          # angstrom, effectively infinite
AIMNET_D3_CUTOFF = 15.0         # angstrom, the calculator's own default
LR_COULOMB_METHODS = ('simple', 'dsf', 'ewald', 'pme')


def _freeze(module):
    for p in module.parameters():
        p.requires_grad_(False)
    return module


class EnGrad_ANI(nn.Module):
    """ANI (torchani). ANI has no charge output, so zeros are returned for charges."""

    def __init__(self, model, elements=ANI2X_ELEMENTS, spec=None):
        super().__init__()
        self.module = model
        self.elements = set(elements) if elements else None
        self.spec = spec
        self.open_shell = False

    def forward(self, coord, numbers, charge, mult=None):
        coord.requires_grad_(True)
        e = self.module((numbers, coord)).energies * HARTREE2EV
        g = torch.autograd.grad([e.sum()], [coord])[0]
        coord.requires_grad_(False)
        return e.to(torch.double), -g, torch.zeros_like(coord[..., 0])


class EnGrad_AIMNet(nn.Module):
    """AIMNet2 TorchScript (.jpt); Coulomb and D3 are inside the model."""

    def __init__(self, model, elements=None, spec=None):
        super().__init__()
        self.module = model
        self.elements = set(elements) if elements else None
        self.spec = spec
        self.open_shell = False

    def forward(self, coord, numbers, charge, mult=None):
        coord.requires_grad_(True)
        _in = dict(coord=coord, numbers=numbers.clamp_min(0), charge=charge)
        with torch.jit.optimized_execution(False):
            _out = self.module(_in)
            e = _out['energy']
            if 'disp_energy' in _out:
                e = e + _out['disp_energy']
            if 'forces' in _out:
                f = _out['forces']
            else:
                g = torch.autograd.grad([e.sum()], [coord])[0]
                f = -g
            charges = _out['charges']
        coord.requires_grad_(False)
        return e.to(torch.double), f, charges


def _nblist(conn, pad_index):
    """Dense neighbour list of one molecule from a boolean contact matrix (N, N): (idx_j, pad)
    of shape (N + 1, M), M = largest neighbour count; padding entries point to pad_index."""
    N = conn.shape[0]
    cnt = conn.sum(1)
    M = max(int(cnt.max()) if N else 0, 1)
    order = torch.argsort((~conn).to(torch.int8), dim=1, stable=True)[:, :M]
    pad = torch.arange(M, device=conn.device)[None, :] >= cnt[:, None]
    idx = torch.where(pad, torch.full_like(order, pad_index), order)
    idx = torch.cat([idx, torch.full((1, M), pad_index, dtype=idx.dtype, device=idx.device)])
    pad = torch.cat([pad, torch.ones((1, M), dtype=torch.bool, device=pad.device)])
    return idx, pad


class EnGrad_AIMNetNB(nn.Module):
    """AIMNet2 TorchScript (.jpt) with neighbour-list input, for large systems (protein pockets):
    the same model as the dense .jpt, but memory grows about linearly with the number of atoms
    instead of quadratically. One molecule per model call: short-range neighbours within the
    model cutoff (aev.rc_s, 5 A) and Coulomb neighbours within 15 A, as the original
    AIMNet2Calculator_NB."""

    COUL_CUTOFF = 15.0                 # angstrom (converted below for a model in bohr)

    def __init__(self, model, elements=None, spec=None):
        super().__init__()
        self.module = model
        self.elements = set(elements) if elements else None
        self.spec = spec
        self.open_shell = False
        self.cutoff = max(float(v) for k, v in model.state_dict().items() if k.endswith('aev.rc_s'))
        # rc_s comes from the model, so it is already in the model's length unit; the Coulomb
        # cutoff is ours, in angstrom, and has to be expressed in the same unit
        self.coul_cutoff = self.COUL_CUTOFF / LENGTH_UNITS[spec.length_unit if spec else 'angstrom']

    def _one(self, coord, numbers, charge):
        n = coord.shape[0]
        c = coord.detach().to(torch.float32)
        d = torch.cdist(c, c)
        eye = torch.eye(n, dtype=torch.bool, device=c.device)
        i1, p1 = _nblist((d < self.cutoff) & ~eye, n)
        i2, p2 = _nblist((d < self.coul_cutoff) & ~eye, n)
        del d
        cp = torch.nn.functional.pad(c, (0, 0, 0, 1)).requires_grad_(True)
        _in = dict(coord=cp, numbers=torch.nn.functional.pad(numbers, (0, 1)),
                   charge=charge.reshape(1).to(torch.float32), idx_j=i1, nb_pad_mask=p1,
                   idx_j_coul=i2, nb_pad_mask_coul=p2,
                   coul_cutoff=torch.tensor(self.coul_cutoff, dtype=torch.float32, device=c.device))
        with torch.jit.optimized_execution(False):
            out = self.module(_in)
            e = out['energy']
            if 'disp_energy' in out:
                e = e + out['disp_energy']
            if 'forces' in out:
                f = out['forces'][:-1]
            else:
                f = -torch.autograd.grad([e.sum()], [cp])[0][:-1]
            q = out['charges'].reshape(-1)[:n]
        return e.detach().reshape(()), f.detach(), q.detach()

    def forward(self, coord, numbers, charge, mult=None):
        B, N = numbers.shape
        e = torch.zeros(B, dtype=torch.double, device=coord.device)
        f = torch.zeros((B, N, 3), dtype=coord.dtype, device=coord.device)
        q = torch.zeros((B, N), dtype=coord.dtype, device=coord.device)
        for b in range(B):
            m = numbers[b] > 0
            eb, fb, qb = self._one(coord[b][m], numbers[b][m], charge[b])
            e[b] = eb.to(torch.double)
            f[b][m] = fb.to(coord.dtype)
            q[b][m] = qb.to(coord.dtype)
        return e, f, q


class EnGrad_AIMNetPT(nn.Module):
    """AIMNet2 v2 .pt through aimnet.calculators.AIMNet2Calculator.

    The calculator adds external Coulomb and DFT-D3 as the model metadata requires. The padded
    batch is sent as one flat list of real atoms with mol_idx (the calculator's packed input),
    so padding never enters the model, on CPU and GPU alike."""

    def __init__(self, calc, spec=None):
        super().__init__()
        self.calc = calc
        self.module = calc.model                       # registers the parameters (device lookup)
        meta = calc.metadata or {}
        impl = meta.get('implemented_species') or []
        self.elements = set(int(z) for z in impl) if impl else (
            set(spec.elements) if spec is not None and spec.elements else None)
        self.spec = spec
        self.metadata = dict(meta)
        self.open_shell = bool(getattr(calc, 'is_nse', False)) or bool(spec is not None and spec.open_shell)

    def forward(self, coord, numbers, charge, mult=None):
        B, N = numbers.shape
        mask = numbers > 0
        nat = mask.sum(1)
        mol_idx = torch.repeat_interleave(torch.arange(B, device=coord.device), nat)
        data = {'coord': coord.detach()[mask].to(torch.float32), 'numbers': numbers[mask],
                'charge': charge.to(torch.float32).reshape(B), 'mol_idx': mol_idx}
        if self.open_shell:
            m = (torch.ones(B, dtype=torch.float32, device=coord.device) if mult is None
                 else torch.as_tensor(mult, dtype=torch.float32, device=coord.device).reshape(B))
            data['mult'] = m
        with torch.enable_grad():
            out = self.calc.eval(data, forces=True, validate_species=False)
        e = out['energy'].detach().reshape(B).to(torch.double)
        f = torch.zeros((B, N, 3), dtype=coord.dtype, device=coord.device)
        f[mask] = out['forces'].detach().reshape(-1, 3).to(coord.dtype)
        q = torch.zeros((B, N), dtype=coord.dtype, device=coord.device)
        if out.get('charges') is not None:
            q[mask] = out['charges'].detach().reshape(-1).to(coord.dtype)
        return e, f, q


class EnGrad_Ensemble(nn.Module):
    """Mean energy, forces and charges of several members (an ensemble of single models)."""

    def __init__(self, members, spec=None):
        super().__init__()
        self.members = nn.ModuleList(members)
        sets = [m.elements for m in members if m.elements is not None]
        self.elements = set.intersection(*map(set, sets)) if sets else None
        self.spec = spec
        self.open_shell = all(getattr(m, 'open_shell', False) for m in members)

    def forward(self, coord, numbers, charge, mult=None):
        es, fs, qs = [], [], []
        for m in self.members:
            e, f, q = m(coord, numbers, charge, mult)
            es.append(e)
            fs.append(f)
            qs.append(q)
        n = float(len(self.members))
        return sum(es) / n, sum(fs) / n, sum(qs) / n


# ---------------------------------------------------------------------------
def _apply_long_range(fn, d3_cutoff=None, d3_smoothing=None, lr_coulomb=None):
    """Tell the AIMNet2Calculator of an aimnet2_pt wrapper which long-range settings to use.

    Only the .pt engine has a calculator to configure: in the dense .jpt the terms are inside
    the TorchScript, and EnGrad_AIMNetNB uses its own cutoffs (aev.rc_s and COUL_CUTOFF).
    Ensembles and unit wrappers are walked through; the return value is the number of
    calculators configured (0: nothing here can take these settings)."""
    inner = getattr(fn, 'inner', None)
    if inner is not None:                                   # EnGrad_Units
        return _apply_long_range(inner, d3_cutoff, d3_smoothing, lr_coulomb)
    members = getattr(fn, 'members', None)
    if members is not None:                                 # EnGrad_Ensemble
        return sum(_apply_long_range(m, d3_cutoff, d3_smoothing, lr_coulomb) for m in members)
    calc = getattr(fn, 'calc', None)                        # EnGrad_AIMNetPT only
    if calc is None:
        return 0
    done = 0
    if d3_cutoff is not None and getattr(calc, 'has_external_dftd3', False):
        calc.set_dftd3_cutoff(cutoff=float(d3_cutoff),
                              smoothing_fraction=float(d3_smoothing or 0.0))
        done = 1
    if lr_coulomb is not None and getattr(calc, 'has_external_coulomb', False):
        calc.set_lrcoulomb_method(str(lr_coulomb))
        done = 1
    return done


def _aimnet_calculator(path, device):
    try:
        from aimnet.calculators import AIMNet2Calculator
    except ImportError as err:
        raise reg.ModelError(
            f'the .pt AIMNet2 models need the aimnet package (pip install aimnet): {err}') from err
    return AIMNet2Calculator(os.path.abspath(path), device=str(device))


def _load_file(path, device, spec=None, elements=None):
    if not os.path.isfile(path):
        raise reg.ModelError(f'model file not found: {path}')
    if path.lower().endswith('.jpt'):
        model = torch.jit.load(path, map_location=device)
        return EnGrad_AIMNet(_freeze(model), elements=elements, spec=spec)
    calc = _aimnet_calculator(path, device)
    _freeze(calc.model)
    return EnGrad_AIMNetPT(calc, spec=spec)


class EnGrad_Units(nn.Module):
    """A model that works in other units, made to look like every other wrapper here.

    PERGAMONN is angstrom and eV everywhere above these wrappers (the optimizers, fmax, the
    restraints), and hartree only in the reported results. A model file whose registry entry
    has a `units:` block (length: bohr, energy: hartree) is wrapped in this class: the
    coordinates are converted on the way in, the energy and the forces on the way out, so
    nothing above the wrapper has to know.

        coordinates   angstrom -> model unit        (/ BOHR2ANGSTROM for bohr)
        energy        model unit -> eV              (* HARTREE2EV for hartree)
        forces        model unit -> eV/angstrom     (hartree/bohr: * 51.422...)
        charges       no unit, passed through
    """

    def __init__(self, inner, spec):
        super().__init__()
        self.inner = inner
        self.spec = spec
        self.length = LENGTH_UNITS[spec.length_unit]        # model length unit in angstrom
        self.energy = ENERGY_UNITS[spec.energy_unit]        # model energy unit in eV
        self.force = self.energy / self.length              # model force unit in eV/angstrom
        self.elements = getattr(inner, 'elements', None)
        self.charged = getattr(inner, 'charged', True)
        self.open_shell = getattr(inner, 'open_shell', False)

    def forward(self, coord, numbers, charge, mult=None):
        c = coord / self.length                             # angstrom -> the model's length unit
        if mult is None:
            e, f, q = self.inner(c, numbers, charge)
        else:
            e, f, q = self.inner(c, numbers, charge, mult)
        return e * self.energy, f * self.force, q


@lru_cache(maxsize=None)
def _load_cached(key, device_str, long_range=None):
    """long_range = (d3_cutoff A, d3_smoothing_fraction, lr_coulomb) or None (the calculator's
    own defaults). It is part of the cache key, so a model configured one way is never handed
    out to a caller that asked for another. fn.long_range records what was applied (None when
    the model carries its own terms and nothing could be set)."""
    fn = _load_uncached(key, device_str, long_range)
    if long_range:
        fn.long_range = long_range if _apply_long_range(fn, *long_range) else None
    return fn


def _load_uncached(key, device_str, long_range=None):
    device = torch.device(device_str)
    if key.endswith('.model') and (os.path.sep in key or os.path.isfile(key)):   # a MACE file
        from pergamonn_mlip.engrad_mace import EnGrad_MACE, load_mace_model
        return EnGrad_MACE(load_mace_model(os.path.abspath(key), device))
    if os.path.sep in key or key.endswith(('.jpt', '.pt')):       # a file outside the registry
        path = key if os.path.isabs(key) else os.path.join(reg.model_dir(), key)
        return _load_file(path, device)
    spec = reg.resolve(key)
    if spec.engine == 'mace':
        from pergamonn_mlip.engrad_mace import EnGrad_MACE, load_mace_model
        path = reg.ensure_files(spec)[0]
        fn = EnGrad_MACE(load_mace_model(path, device), spec=spec)
        fn.charged = spec.charged
        return fn
    if spec.engine == 'ani':
        import torchani
        model = torchani.models.ANI2x(periodic_table_index=True).to(device)
        return EnGrad_ANI(_freeze(model), elements=spec.elements or ANI2X_ELEMENTS, spec=spec)
    paths = reg.ensure_files(spec)
    if spec.engine == 'aimnet2_jpt_nb':
        model = torch.jit.load(paths[0], map_location=device)
        return EnGrad_AIMNetNB(_freeze(model), elements=spec.elements, spec=spec)
    if len(paths) == 1:
        return _load_file(paths[0], device, spec=spec, elements=spec.elements)
    members = [_load_cached(f'{spec.name}:{i}', device_str, long_range)
               for i in range(len(paths))]
    return EnGrad_Ensemble(members, spec=spec)


def load_engrad_fn(key, device='cpu', long_range=None):
    """Load (once per process) the wrapper of a registry model ('name' or 'name:n') or a file.

    long_range = (d3_cutoff A, d3_smoothing_fraction, lr_coulomb method) configures the
    long-range terms of an aimnet2_pt model (pergamonn_utilities.long_range); None leaves the
    calculator's own defaults, and a model whose terms are inside the file is left alone."""
    fn = _load_cached(str(key), str(torch.device(device)), long_range)
    spec = getattr(fn, 'spec', None)
    if spec is not None and (spec.length_unit != 'angstrom' or spec.energy_unit != 'ev'):
        return EnGrad_Units(fn, spec)       # bohr / hartree model: converted to angstrom and eV
    return fn


def element_errors(engrad_fn, numbers_per_mol, model_key=None, charges=None, mults=None):
    """Per molecule: None, or the error text when the model cannot be used for it: elements it
    does not support, (when charges are given) a charge on a neutral-only model, or (when mults
    are given) a multiplicity that does not fit the electrons or that needs an open-shell model."""
    key = model_key or (engrad_fn.spec.key if getattr(engrad_fn, 'spec', None) else 'model')
    elements = getattr(engrad_fn, 'elements', None)
    out = [reg.element_error(elements, nums, key) for nums in numbers_per_mol]
    if charges is not None:
        ok = getattr(engrad_fn, 'charged', True)
        for i, nums in enumerate(numbers_per_mol):
            if out[i] is None and nums:
                out[i] = reg.charge_error(ok, charges[i], key)
    if mults is not None:
        op = getattr(engrad_fn, 'open_shell', False)
        for i, nums in enumerate(numbers_per_mol):
            if out[i] is None and nums:
                out[i] = reg.multiplicity_error(op, mults[i], nums, charges[i] if charges else 0, key)
    return out


# ---------------------------------------------------------------------------
class EnGradASE:
    """ASE calculator around any wrapper above (one molecule; for engine: ase)."""

    def __new__(cls, engrad_fn, charge=0.0):
        from ase.calculators.calculator import Calculator, all_changes

        class _Calc(Calculator):
            implemented_properties = ['energy', 'forces', 'free_energy', 'charges']

            def __init__(self, fn, q):
                super().__init__()
                self.fn = fn
                self.charge = float(q)
                self.mult = 1
                self.device = next(fn.parameters()).device

            def do_reset(self):
                self.charge = 0.0
                self.mult = 1

            def set_charge(self, q):
                self.charge = float(q)

            def set_mult(self, m):
                self.mult = int(m)

            def calculate(self, atoms=None, properties=('energy',), system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                nums = list(self.atoms.numbers)
                err = reg.element_error(getattr(self.fn, 'elements', None), nums,
                                        getattr(getattr(self.fn, 'spec', None), 'key', 'model'))
                err = err or reg.charge_error(getattr(self.fn, 'charged', True), self.charge,
                                              getattr(getattr(self.fn, 'spec', None), 'key', 'model'))
                err = err or reg.multiplicity_error(
                    getattr(self.fn, 'open_shell', False), self.mult, nums, self.charge,
                    getattr(getattr(self.fn, 'spec', None), 'key', 'model'))
                if err:
                    raise ValueError(err)
                c = torch.as_tensor(self.atoms.positions, dtype=torch.float32, device=self.device)[None]
                z = torch.as_tensor(nums, dtype=torch.long, device=self.device)[None]
                q = torch.tensor([self.charge], dtype=torch.float32, device=self.device)
                m = torch.tensor([float(self.mult)], dtype=torch.float32, device=self.device)
                with torch.enable_grad():
                    e, f, ch = self.fn(c, z, q, m)
                e = e.detach()
                self.results['energy'] = float(e[0])
                self.results['free_energy'] = float(e[0])
                self.results['forces'] = f[0].detach().cpu().double().numpy()
                self.results['charges'] = ch[0].detach().cpu().double().numpy()

        return _Calc(engrad_fn, charge)


def describe(engrad_fn):
    """One line for the logs."""
    spec = getattr(engrad_fn, 'spec', None)
    return spec.summary() if spec is not None else 'model from file'


__all__ = ['EnGrad_ANI', 'EnGrad_AIMNet', 'EnGrad_AIMNetPT', 'EnGrad_Ensemble', 'EnGradASE',
           'load_engrad_fn', 'element_errors', 'describe',
           'FULL_D3_CUTOFF', 'AIMNET_D3_CUTOFF', 'LR_COULOMB_METHODS']
