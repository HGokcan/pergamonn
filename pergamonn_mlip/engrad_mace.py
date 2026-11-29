"""MACE potentials (mace-torch) with the PERGAMONN energy / force interface:

    forward(coord (B, N, 3) A, numbers (B, N) long, charge (B,), mult (B,) or None) ->
        (E (B,) float64 eV, F (B, N, 3) eV/A, q (B, N) e; zeros, MACE gives no charges here)

The molecular graph is built here from the padded batch (no ASE, no MACE data loader):
  * edges: every ordered pair of real atoms of the same molecule closer than the model's r_max
    (padding atoms, numbers <= 0, and self pairs left out); no periodic images (shifts 0)
  * node_attrs: one-hot of each atom's element in the model's element table
  * batch / ptr / head per molecule; total_charge and total_spin (= spin multiplicity, the MACE
    convention, e.g. 2 for a radical) per molecule, used by models with a charge / spin
    embedding (MACE-OMOL-0), ignored by the others (MACE-OFF24)
The model runs in float64. Loading needs mace-torch (pip install mace-torch); this module is
imported only when a MACE model is loaded.
"""
import torch
from torch import nn


def load_mace_model(path, device):
    """The MACE model saved in path (a pickled torch module; needs the mace package)."""
    try:
        import mace  # noqa: F401  (the pickled model refers to mace.modules classes)
    except ImportError as err:
        from pergamonn_mlip.registry import ModelError
        raise ModelError(f'the MACE models need the mace-torch package (pip install mace-torch): {err}') \
            from err
    model = torch.load(path, map_location=device, weights_only=False)
    model = model.to(device).double().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _head_index(model):
    """Index of the head to use: the only one, else 'default' / 'Default', else the last."""
    heads = list(getattr(model, 'heads', None) or ['Default'])
    if len(heads) == 1:
        return 0
    for i, h in enumerate(heads):
        if str(h).lower() == 'default':
            return i
    return len(heads) - 1


class EnGrad_MACE(nn.Module):
    def __init__(self, model, spec=None):
        super().__init__()
        self.module = model
        self.spec = spec
        z = [int(x) for x in model.atomic_numbers.tolist()]
        self.elements = set(z)
        self.r_max = float(model.r_max)
        self.open_shell = bool(spec is not None and spec.open_shell)
        self.head = _head_index(model)
        self.heads = list(getattr(model, 'heads', None) or ['Default'])
        zmap = torch.full((max(z) + 1,), -1, dtype=torch.long)
        for i, zz in enumerate(z):
            zmap[zz] = i
        self.register_buffer('zmap', zmap, persistent=False)
        self.n_elem = len(z)
        self.dtype = next(model.parameters()).dtype

    def forward(self, coord, numbers, charge, mult=None):
        dev = coord.device
        B, N = numbers.shape
        mask = numbers > 0                                          # (B, N) real atoms
        nat = mask.sum(1)
        pos = coord.detach().to(self.dtype)
        # flat index of every real atom (padding is a tail per molecule)
        flat = torch.full((B, N), -1, dtype=torch.long, device=dev)
        flat[mask] = torch.arange(int(nat.sum()), device=dev)
        # edges within r_max, per molecule
        d = torch.cdist(pos, pos)                                   # (B, N, N)
        eye = torch.eye(N, dtype=torch.bool, device=dev)[None]
        pair = (d < self.r_max) & mask[:, :, None] & mask[:, None, :] & ~eye
        b, i, j = torch.nonzero(pair, as_tuple=True)
        edge_index = torch.stack([flat[b, j], flat[b, i]])          # sender j -> receiver i
        z = numbers[mask].clamp_min(0)
        idx = self.zmap.to(dev)[z]
        node_attrs = torch.zeros((len(z), self.n_elem), dtype=self.dtype, device=dev)
        node_attrs[torch.arange(len(z), device=dev), idx] = 1.0
        positions = pos[mask].clone().requires_grad_(True)
        n_edges = edge_index.shape[1]
        mol = torch.arange(B, device=dev)
        data = {
            'positions': positions,
            'node_attrs': node_attrs,
            'edge_index': edge_index,
            'shifts': torch.zeros((n_edges, 3), dtype=self.dtype, device=dev),
            'unit_shifts': torch.zeros((n_edges, 3), dtype=self.dtype, device=dev),
            'cell': torch.zeros((3 * B, 3), dtype=self.dtype, device=dev),
            'batch': torch.repeat_interleave(mol, nat),
            'ptr': torch.cat([torch.zeros(1, dtype=torch.long, device=dev), torch.cumsum(nat, 0)]),
            'head': torch.full((B,), self.head, dtype=torch.long, device=dev),
            'total_charge': charge.to(self.dtype).reshape(B),
            'total_spin': (torch.ones(B, dtype=self.dtype, device=dev) if mult is None or not self.open_shell
                           else torch.as_tensor(mult, dtype=self.dtype, device=dev).reshape(B)),
            'weight': torch.ones(B, dtype=self.dtype, device=dev),
        }
        with torch.enable_grad():
            out = self.module(data, training=False, compute_force=True)
        e = out['energy'].detach().reshape(B).to(torch.float64)
        f = torch.zeros((B, N, 3), dtype=coord.dtype, device=dev)
        f[mask] = out['forces'].detach().to(coord.dtype)
        q = torch.zeros((B, N), dtype=coord.dtype, device=dev)
        return e, f, q
