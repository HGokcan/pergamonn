"""Batched geometry optimization of many molecules at once with FIRE, with
optional restraints on internal coordinates.

* Molecules of different sizes are padded; padded atoms get zero force and do
  not count in the convergence criteria.
* Convergence (per molecule): max per-atom force <= fmax AND RMS of the
  per-atom force norms (over the real atoms) <= frms, both in eV/A.
* Molecules that do not converge within max_steps are kept and reported with
  converged=False (and their last structure and energy).
* With restraints, the force is NNP + restraint force. When a molecule has
  converged, its restrained coordinates are checked; if they are further than
  the tolerance from their targets, the restraint shift is updated
  (augmented Lagrangian, see restraints.py) and the molecule is optimized
  again, up to max_rounds rounds. Reported energies are NNP energies only.

FIRE follows Bitzek et al., PRL 97, 170201 (2006), as implemented in ASE,
with one state per molecule. Parameters are those of the original batchopt.py.
"""
import math
import sys
from datetime import datetime
from time import perf_counter

import numpy as np
import torch

from pergamonn.utilities.units import EV2HARTREE, EV2KCAL


class FIRE:
    def __init__(self, B, N, device, dt=0.1, dt_max=0.1, n_min=5, maxstep=0.1,
                 finc=1.5, fdec=0.7, astart=0.1, fa=0.99):
        self.dt0, self.dt_max, self.n_min, self.maxstep = dt, dt_max, n_min, maxstep
        self.finc, self.fdec, self.astart, self.fa = finc, fdec, astart, fa
        self.v = torch.zeros(B, N, 3, dtype=torch.float64, device=device)
        self.dt = torch.full((B,), dt, dtype=torch.float64, device=device)
        self.a = torch.full((B,), astart, dtype=torch.float64, device=device)
        self.n = torch.zeros(B, dtype=torch.long, device=device)

    def reset(self, rows):
        self.v[rows] = 0.0
        self.dt[rows] = self.dt0
        self.a[rows] = self.astart
        self.n[rows] = 0

    @torch.no_grad()
    def step(self, rows, f):
        """Displacement for the molecules `rows` given their forces f (n, N, 3)."""
        v, dt, a, n = self.v[rows], self.dt[rows], self.a[rows], self.n[rows]
        e3 = (slice(None), None, None)
        p = (f * v).flatten(1).sum(1)
        up = p > 0.0
        fnorm = f.flatten(1).norm(dim=1).clamp_min(1e-30)
        vnorm = v.flatten(1).norm(dim=1)
        v_mix = (1.0 - a)[e3] * v + (a * vnorm / fnorm)[e3] * f
        v = torch.where(up[e3], v_mix, torch.zeros_like(v))
        grow = up & (n > self.n_min)
        dt = torch.where(grow, (dt * self.finc).clamp(max=self.dt_max), dt)
        a = torch.where(grow, a * self.fa, a)
        n = torch.where(up, n + 1, torch.zeros_like(n))
        dt = torch.where(up, dt, dt * self.fdec)
        a = torch.where(up, a, torch.full_like(a, self.astart))
        v = v + dt[e3] * f
        dr = dt[e3] * v
        drn = dr.flatten(1).norm(dim=1).clamp_min(1e-30)
        dr = dr * (self.maxstep / drn).clamp(max=1.0)[e3]
        self.v[rows], self.dt[rows], self.a[rows], self.n[rows] = v, dt, a, n
        return dr


class BatchOptimizer:
    """Optimize a padded batch of molecules.

    engrad_fn: forward(coord float32 (n,N,3), numbers (n,N), charge (n,)) -> (E eV, F eV/A, q)
    coord: (B, N, 3) array (Angstrom), numbers (B, N), charge (B,), natoms (B,)
    restraints: RestraintSet or None
    restraint_tol: deg for angular kinds, Angstrom for bonds
    exact: hold the restrained coordinates exactly from the first step (SHAKE-like
           projection + FIRE on the projected forces, up to max_steps) instead of
           penalty rounds; for starts that already sit at the targets (PES scans)
    frozen: (B, N) bool, atoms held fixed (zero force, not moved, left out of fmax / frms)
    groups, purge: early removal of nearly converged high-energy structures (conformer
           searches). groups (B,) ints: structures with the same group id are conformers of
           one molecule. purge = dict(fmax=eV/A, frms=eV/A, de=eV): a structure whose forces
           are already below fmax and frms but whose energy is more than de above the
           lowest energy of its group is stopped (reported in 'purged', not converged).
    """

    def __init__(self, engrad_fn, coord, numbers, charge, natoms,
                 fmax=0.003, frms=0.002, max_steps=5000, report_every=50, stall_steps=1000,
                 batchsize_atoms=24576, restraints=None, restraint_tol=0.01,
                 max_rounds=20, polish=True, polish_max_steps=2000, out=None, exact=False,
                 groups=None, purge=None, mult=None, frozen=None):
        self.engrad_fn = engrad_fn
        dev = next(engrad_fn.parameters()).device
        self.device = dev
        self.pos = torch.as_tensor(np.asarray(coord), dtype=torch.float64, device=dev).clone()
        self.numbers = torch.as_tensor(np.asarray(numbers), dtype=torch.long, device=dev)
        self.charge = torch.as_tensor(np.asarray(charge), dtype=torch.float32, device=dev)
        # spin multiplicity per molecule (used by open-shell models only); default singlet
        self.mult = torch.as_tensor(np.ones(len(np.asarray(charge))) if mult is None else np.asarray(mult),
                                    dtype=torch.float32, device=dev)
        self.open_shell = bool(getattr(engrad_fn, 'open_shell', False))
        B, N = self.numbers.shape
        self.B, self.N = B, N
        self.natoms = torch.as_tensor(np.asarray(natoms), dtype=torch.long, device=dev)
        self.atom_mask = (torch.arange(N, device=dev)[None, :] < self.natoms[:, None])
        # frozen atoms (B, N) bool: zero force, never moved, not counted in the convergence
        # (pocket optimization: everything but the ligand and the free side chains)
        self.move_mask = self.atom_mask.clone()
        if frozen is not None:
            fr = torch.as_tensor(np.asarray(frozen), dtype=torch.bool, device=dev)
            self.move_mask &= ~fr
        self.n_free = self.move_mask.sum(1).clamp_min(1)
        self.fmax, self.frms = float(fmax), float(frms)
        self.max_steps, self.report_every = int(max_steps), max(1, int(report_every))
        # a molecule whose best fmax has not improved for this many steps is stopped: with
        # float32 forces the residual has a noise floor, and a threshold below it is never
        # reached, so FIRE would otherwise run every one of max_steps at the floor. 0 = off.
        self.stall_steps = int(stall_steps)
        self.stall_rel = 1e-3                # an improvement of 0.1% of the best counts
        self.best_fmax = torch.full((self.B,), float('inf'), dtype=torch.float64, device=dev)
        self.stalled_for = torch.zeros(self.B, dtype=torch.long, device=dev)
        self.stalled = torch.zeros(self.B, dtype=torch.bool, device=dev)
        self.per_call = max(1, int(batchsize_atoms) // max(N, 1))
        self.restraints = restraints
        self.restraint_tol = float(restraint_tol)
        self.max_rounds = int(max_rounds)
        # molecules still above restraint_tol after the penalty rounds (or whose deviation
        # stalls, e.g. two torsions about the same bond) are finished with an exact
        # constraint projection, as ASE FixInternals does: SHAKE-like correction of the
        # positions + FIRE on the forces projected onto the constraint surface
        self.polish = bool(polish)
        self.polish_max_steps = int(polish_max_steps)
        self.exact = bool(exact) and restraints is not None
        if self.exact:
            self.polish_max_steps = self.max_steps
        self.polished = torch.zeros(self.B, dtype=torch.bool, device=dev)
        self.out = out if out is not None else sys.stdout   # resolved now: follows redirect_stdout
        self.groups = (torch.as_tensor(np.asarray(groups), dtype=torch.long, device=dev)
                       if groups is not None else torch.zeros(self.B, dtype=torch.long, device=dev))
        self.purge = dict(purge) if purge else None
        if self.purge is not None and restraints is not None:
            raise ValueError('purge is only available without restraints')
        self.e_last = torch.full((self.B,), float('inf'), dtype=torch.float64, device=dev)
        self.purged = torch.zeros(self.B, dtype=torch.bool, device=dev)
        self.fire = FIRE(B, N, dev)

    def _print(self, *args):
        print(*args, file=self.out, flush=True)

    # ------------------------------------------------------------------
    def _nnp(self, rows):
        """NNP energies (eV, float64) and masked forces (float64) for rows."""
        es, fs = [], []
        for chunk in rows.split(self.per_call):
            args = (self.pos[chunk].to(torch.float32), self.numbers[chunk], self.charge[chunk])
            if self.open_shell:                       # only open-shell models take the multiplicity
                args = args + (self.mult[chunk],)
            e, f, _ = self.engrad_fn(*args)
            es.append(e.detach().to(torch.float64))
            fs.append(f.detach().to(torch.float64))
        f = torch.cat(fs) * self.move_mask[rows][..., None]
        return torch.cat(es), f

    def _total(self, rows):
        e, f = self._nnp(rows)
        if self.restraints is not None:
            _, fr = self.restraints.forces(self.pos[rows], rows)
            f = f + fr * self.move_mask[rows][..., None]
        return e, f

    def _stalled(self, rows, fmx):
        """(B,)-indexed bool for rows: the best fmax has not improved for stall_steps steps.

        Called once per step with the fmax of the molecules that are still active. The best
        value only falls, so a molecule that is still descending resets its counter; one
        sitting at the precision floor does not, and is stopped and reported as stalled
        rather than running to max_steps.
        """
        fmx = fmx.to(torch.float64)
        if self.stall_steps <= 0:
            return torch.zeros(len(rows), dtype=torch.bool, device=self.device)
        better = fmx < self.best_fmax[rows] * (1.0 - self.stall_rel)
        self.best_fmax[rows] = torch.minimum(self.best_fmax[rows], fmx)
        self.stalled_for[rows] = torch.where(better, torch.zeros_like(self.stalled_for[rows]),
                                             self.stalled_for[rows] + 1)
        return self.stalled_for[rows] >= self.stall_steps

    def _stall_note(self, i):
        """The error text of a stalled molecule: where it stopped and what it needed."""
        return (f'stalled at fmax {float(self.best_fmax[i]):.5f} eV/A (no improvement in '
                f'{self.stall_steps} steps; needs fmax <= {self.fmax} and frms <= {self.frms}). '
                f'With float32 forces a threshold below the residual noise is never reached: '
                f'loosen fmax / frms, or run on the CPU')

    def _force_stats(self, f, rows):
        fa = f.norm(dim=-1)                                     # (n, N), 0 for padding
        fmax = fa.max(dim=-1)[0]
        frms = (fa.pow(2).sum(-1) / self.n_free[rows].to(fa.dtype)).sqrt()
        return fmax, frms

    def _max_dev(self, rows):
        if self.restraints is None:
            return torch.zeros(len(rows), dtype=torch.float64, device=self.device)
        return self.restraints.max_abs_deviation(self.pos[rows], rows)

    # ------------------------------------------------------------------
    # exact constraint projection
    def _constraint_tol(self):
        """SHAKE convergence in the restraint units (rad or A): 1/1000 of the tolerance."""
        tol = self.restraint_tol if self.restraints.kind == 'bond' else math.radians(self.restraint_tol)
        return 1e-3 * tol

    def _Ainv(self, G, rows):
        Gf = G.flatten(2)                                       # (n, M, 3N)
        mask = self.restraints.mask[rows]
        A = Gf @ Gf.transpose(1, 2) + torch.diag_embed((~mask).to(Gf.dtype))
        return Gf, torch.linalg.pinv(A, rtol=1e-10, hermitian=True)

    def _project(self, v, G, rows):
        """Remove from v (n, N, 3) its components along the constraint gradients."""
        Gf, Ainv = self._Ainv(G, rows)
        vf = v.reshape(len(rows), -1, 1)
        corr = Gf.transpose(1, 2) @ (Ainv @ (Gf @ vf))
        return v - corr.view_as(v)

    def _shake(self, rows, iters=50):
        """Move the positions of rows onto the constraint surface (Newton / SHAKE)."""
        tol = self._constraint_tol()
        for _ in range(iters):
            c, G = self.restraints.constraint_jacobian(self.pos[rows], rows)
            if float(c.abs().max()) <= tol:
                return True
            Gf, Ainv = self._Ainv(G, rows)
            dx = (Gf.transpose(1, 2) @ (Ainv @ c[..., None])).view_as(self.pos[rows])
            with torch.no_grad():
                self.pos[rows] -= dx * self.move_mask[rows][..., None]
        c, _ = self.restraints.constraint_jacobian(self.pos[rows], rows)
        return float(c.abs().max()) <= tol

    def _polish(self, rows, failed, errors, t0):
        """FIRE on the constraint surface for rows; returns (converged, steps)."""
        n = len(rows)
        self._print(f'  exact constraint projection for {n} molecule(s), '
                    f'at most {self.polish_max_steps} steps')
        self.polished[rows] = True
        self.fire.reset(rows)
        self._shake(rows)
        conv = torch.zeros(n, dtype=torch.bool, device=self.device)
        psteps = torch.zeros(n, dtype=torch.long, device=self.device)
        active = torch.ones(n, dtype=torch.bool, device=self.device)
        it, n_stall = 0, 0
        if self.stall_steps > 0:
            self._print(f'  stopped early if fmax does not improve for {self.stall_steps} steps')
        while active.any():
            loc = torch.where(active)[0]
            r = rows[loc]
            e, f = self._nnp(r)
            bad = ~torch.isfinite(e) | ~torch.isfinite(f).flatten(1).all(1)
            for i in r[bad].tolist():
                errors[i] = 'non-finite energy or forces'
            failed[r[bad]] = True
            _, G = self.restraints.constraint_jacobian(self.pos[r], r)
            fp = self._project(f, G, r)
            fmx, frm = self._force_stats(fp, r)
            ok = (fmx <= self.fmax) & (frm <= self.frms) & ~bad
            conv[loc[ok]] = True
            stall = self._stalled(r, fmx) & ~ok & ~bad
            for i in r[stall].tolist():
                errors[i] = self._stall_note(i)
            self.stalled[r[stall]] = True
            n_stall += int(stall.sum())
            done = ok | bad | stall | (psteps[loc] >= self.polish_max_steps)
            go = ~done
            if go.any():
                gr = r[go]
                dr = self.fire.step(gr, fp[go])
                with torch.no_grad():
                    self.pos[gr] += dr * self.move_mask[gr][..., None]
                    self.fire.v[gr] = self._project(self.fire.v[gr], G[go], gr)
                self._shake(gr)
                psteps[loc[go]] += 1
            active[loc[done]] = False
            it += 1
            if it % self.report_every == 0 or not active.any():
                fm = float(fmx[go].max()) if go.any() else float(fmx.max())
                tail = f'  stalled {n_stall}' if n_stall else ''
                self._print(f'  constrained step {it:5d}  converged {int(conv.sum()):4d}/{n}  '
                            f'max fmax(active) {fm:.5f}  {perf_counter() - t0:7.1f} s{tail}')
        return conv, psteps

    # ------------------------------------------------------------------
    def run(self):
        B, dev = self.B, self.device
        steps = torch.zeros(B, dtype=torch.long, device=dev)
        force_conv = torch.zeros(B, dtype=torch.bool, device=dev)
        failed = torch.zeros(B, dtype=torch.bool, device=dev)
        active = torch.ones(B, dtype=torch.bool, device=dev)
        errors = [None] * B

        now = datetime.now().strftime('%H:%M:%S')
        self._print(f'Batch FIRE optimization of {B} molecule(s), padded to {self.N} atoms, at {now}')
        self._print(f'  convergence: fmax <= {self.fmax} eV/A and frms <= {self.frms} eV/A, '
                    f'at most {self.max_steps} steps per molecule')
        if self.purge is not None:
            self._print(f"  early removal: forces below fmax {self.purge['fmax']} / frms "
                        f"{self.purge['frms']} eV/A and more than {self.purge['de'] * EV2KCAL:.1f} "
                        f"kcal/mol above the lowest conformer of the same molecule")
        if self.restraints is not None:
            unit = 'A' if self.restraints.kind == 'bond' else 'deg'
            if self.exact:
                self._print(f'  restraints: {self.restraints.kind}, held exactly from the start '
                            f'(constraint projection), tolerance {self.restraint_tol} {unit}')
            else:
                self._print(f'  restraints: {self.restraints.kind}, k = {self.restraints.k}, '
                            f'tolerance {self.restraint_tol} {unit}, up to {self.max_rounds} rounds')

        rnd, t0, total_steps = 0, perf_counter(), 0
        prev_d = torch.full((B,), float('inf'), dtype=torch.float64, device=dev)
        if self.exact:                                 # no penalty rounds: constraints from step 1
            conv, psteps = self._polish(torch.arange(B, device=dev), failed, errors, t0)
            force_conv[:] = conv
            steps += psteps
            active[:] = False
        while not self.exact:
            while active.any():
                rows = torch.where(active)[0]
                e, f = self._total(rows)
                bad = ~torch.isfinite(e) | ~torch.isfinite(f).flatten(1).all(1)
                for r in rows[bad].tolist():
                    errors[r] = 'non-finite energy or forces'
                failed[rows[bad]] = True
                fmx, frm = self._force_stats(f, rows)
                conv = (fmx <= self.fmax) & (frm <= self.frms) & ~bad
                force_conv[rows[conv]] = True
                stall = self._stalled(rows, fmx) & ~conv & ~bad
                for r in rows[stall].tolist():
                    errors[r] = self._stall_note(r)
                self.stalled[rows[stall]] = True
                done = conv | bad | stall | (steps[rows] >= self.max_steps)
                if self.purge is not None:
                    self.e_last[rows] = torch.where(bad, torch.full_like(e, float('inf')),
                                                    e.to(torch.float64))
                    low = (fmx <= self.purge['fmax']) & (frm <= self.purge['frms']) & ~done
                    if low.any():
                        gmin = torch.full((int(self.groups.max()) + 1,), float('inf'),
                                          dtype=torch.float64, device=dev)
                        gmin = gmin.scatter_reduce(0, self.groups, self.e_last, reduce='amin')
                        de = self.e_last[rows] - gmin[self.groups[rows]]
                        pg = low & (de > self.purge['de'])
                        self.purged[rows[pg]] = True
                        done = done | pg
                go = ~done
                if go.any():
                    gr = rows[go]
                    dr = self.fire.step(gr, f[go])
                    with torch.no_grad():
                        self.pos[gr] += dr * self.move_mask[gr][..., None]
                    steps[gr] += 1
                active[rows[done]] = False
                total_steps += 1
                if total_steps % self.report_every == 0 or not active.any():
                    n_act = int(active.sum())
                    fm = float(fmx[go].max()) if go.any() else float(fmx.max())
                    pur = f'  purged {int(self.purged.sum()):4d}' if self.purge is not None else ''
                    pur += f'  stalled {int(self.stalled.sum()):3d}' if bool(self.stalled.any()) else ''
                    self._print(f'  step {total_steps:6d}  converged {int(force_conv.sum()):4d}  '
                                f'active {n_act:4d}  failed {int(failed.sum()):3d}{pur}  '
                                f'max fmax(active) {fm:.5f}  {perf_counter() - t0:7.1f} s')

            if self.restraints is None:
                break
            rows = torch.where(force_conv & ~failed)[0]
            if len(rows) == 0:
                break
            d = self._max_dev(rows)
            need = (d > self.restraint_tol) & (steps[rows] < self.max_steps)
            self._print(f'  restraint round {rnd}: max deviation {float(d.max()):.2e}, '
                        f'{int(need.sum())} molecule(s) above tolerance')
            if not need.any() or rnd + 1 >= self.max_rounds:
                break
            stalled = d > 0.75 * prev_d[rows]          # less than 25% better than last round
            prev_d[rows] = d
            if self.polish and rnd >= 1 and bool(stalled[need].all()):
                self._print(f'  restraint deviation stalls; finishing with the exact constraint projection')
                break
            nr = rows[need]
            self.restraints.update_shift_rows(self.pos[nr], nr)
            self.fire.reset(nr)
            force_conv[nr] = False
            active[nr] = True
            rnd += 1

        if self.restraints is not None and self.polish and not self.exact:
            rows = torch.where(force_conv & ~failed)[0]
            if len(rows):
                d = self._max_dev(rows)
                pr = rows[d > self.restraint_tol]
                if len(pr):
                    pconv, psteps = self._polish(pr, failed, errors, t0)
                    force_conv[pr] = pconv
                    steps[pr] += psteps

        # final energies and forces at the final structures
        ok = torch.where(~failed)[0]
        energy = torch.full((B,), float('nan'), dtype=torch.float64, device=dev)
        fmax_out = torch.full((B,), float('nan'), dtype=torch.float64, device=dev)
        max_dev = torch.full((B,), float('nan'), dtype=torch.float64, device=dev)
        if len(ok):
            e_nnp, f_tot = self._nnp(ok)                       # one model call
            if self.restraints is not None:
                pol = self.polished[ok]
                if (~pol).any():                               # penalty forces (penalty rounds)
                    _, fr = self.restraints.forces(self.pos[ok[~pol]], ok[~pol])
                    f_tot[~pol] = f_tot[~pol] + fr * self.move_mask[ok[~pol]][..., None]
                if pol.any():                                  # projected forces (exact constraint)
                    _, G = self.restraints.constraint_jacobian(self.pos[ok[pol]], ok[pol])
                    f_tot[pol] = self._project(f_tot[pol], G, ok[pol])
            energy[ok] = e_nnp
            fmax_out[ok] = self._force_stats(f_tot, ok)[0]
            if self.restraints is not None:
                max_dev[ok] = self._max_dev(ok)
        within = torch.ones(B, dtype=torch.bool, device=dev)
        if self.restraints is not None:
            within = max_dev <= self.restraint_tol
        converged = force_conv & ~failed & within

        now = datetime.now().strftime('%H:%M:%S')
        self._print(f'Finished at {now}: {int(converged.sum())}/{B} converged, '
                    f'{int(failed.sum())} failed'
                    + (f', {int(self.purged.sum())} removed early (high energy)' if self.purge is not None else '')
                    + (f', {int(self.stalled.sum())} stalled' if bool(self.stalled.any()) else '')
                    + f', {perf_counter() - t0:.1f} s')

        return {
            'positions': self.pos.detach().cpu().numpy(),
            'energy_hartree': (energy * EV2HARTREE).cpu().numpy(),
            'fmax_eV_per_A': fmax_out.cpu().numpy(),
            'converged': converged.cpu().numpy(),
            'steps': steps.cpu().numpy(),
            'max_dev': max_dev.cpu().numpy() if self.restraints is not None else None,
            'rounds': rnd + 1,
            'errors': errors,
            'purged': self.purged.cpu().numpy(),
        }
