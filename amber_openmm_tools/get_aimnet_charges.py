import torch
from torch import nn, Tensor
import numpy as np
from datetime import datetime
from time import perf_counter

from openbabel import pybel
import sys,os
import argparse
    
from amber_openmm_tools.pdb_chg import get_pdb_chg

"""
	PERSONAL USE ONLY!!!
	code belongs to Roman Zubatyuk
	small modifications were done by Hatice Gokcan
	
"""

@torch.jit.script
class FIRE():
    def __init__(self, M:int, N:int, device:'str'):
        ## default parameters
        self.dt_max = 0.1
        self.Nmin = 5
        self.maxstep = 0.1
        self.finc = 1.5
        self.fdec = 0.7
        self.astart = 0.1
        self.fa = 0.99
        self.v = torch.zeros(M, N, 3, device=device)
        self.Nsteps = torch.zeros(M, dtype=torch.long, device=device)
        self.dt = torch.full((M,), 0.1, device=device)
        self.a = torch.full((M,), self.astart, device=device)

    def __call__(self, forces):
        vf = (forces * self.v).flatten(-2, -1).sum(-1)
        w_vf = vf > 0.0
        if w_vf.all():
            a = self.a.unsqueeze(-1).unsqueeze(-1)
            v = self.v
            f = forces
            self.v = (1.0 - a) * v + a * v.flatten(-2, -1).norm(p=2, dim=-1).unsqueeze(-1).unsqueeze(-1) * f / f.flatten(-2, -1).norm(p=2, dim=-1).unsqueeze(-1).unsqueeze(-1)
            self.Nsteps += 1
        elif w_vf.any():
            a = self.a[w_vf].unsqueeze(-1).unsqueeze(-1)
            v = self.v[w_vf]
            f = forces[w_vf]
            self.v[w_vf] = (1.0 - a) * v + a * v.flatten(-2, -1).norm(p=2, dim=-1).unsqueeze(-1).unsqueeze(-1) * f / f.flatten(-2, -1).norm(p=2, dim=-1).unsqueeze(-1).unsqueeze(-1)

            w_N = self.Nsteps > self.Nmin
            w_vfN = w_vf & w_N
            self.dt[w_vfN] = (self.dt[w_vfN] * self.finc).clamp(max=self.dt_max)
            self.a[w_vfN] *= self.fa
            self.Nsteps[w_vfN] += 1

        w_vf = ~w_vf
        if w_vf.all():
            self.v[:] = 0.0
            self.a[:] = torch.tensor(self.astart, device=self.a.device)
            self.dt[:] *= self.fdec
            self.Nsteps[:] = 0
        elif w_vf.any():
            self.v[w_vf] = torch.tensor(0.0, device=self.v.device)
            self.a[w_vf] = torch.tensor(self.astart, device=self.a.device)
            self.dt[w_vf] *= self.fdec
            self.Nsteps[w_vf] = torch.tensor(0, device=self.v.device)

        dt = self.dt.unsqueeze(-1).unsqueeze(-1)
        self.v += dt * forces
        dr = dt * self.v
        normdr = dr.flatten(-2, -1).norm(p=2, dim=-1).unsqueeze(-1).unsqueeze(-1)
        dr *= (self.maxstep / normdr).clamp(max=1.0)
        return dr


    def clean(self, mask):
        # types: (Tensor) -> bool
        mask = ~ mask
        self.v = self.v[mask]
        self.Nsteps = self.Nsteps[mask]
        self.dt = self.dt[mask]
        self.a = self.a[mask]
        return True


class EnGrad_ANI(nn.Module):
    """Wrapper for ANI"""
    def __init__(self, model):
        super().__init__()
        self.module = model

    def forward(self, coord, numbers, charge):
        coord.requires_grad_(True)
        e = self.module((numbers, coord)).energies * 27.211396641308
        g = torch.autograd.grad([e.sum()], [coord])[0]
        assert g is not None
        coord.requires_grad_(False)
        return e.to(torch.double), -g

class EnGrad_AIMNet(nn.Module):
    """Wrapper for AIMNet"""
    def __init__(self, model):
        super().__init__()
        self.module = model

    def forward(self, coord, numbers, charge):
        coord.requires_grad_(True)
        _in = dict(coord=coord, numbers=numbers, charge=charge)
        with torch.jit.optimized_execution(False):
            _out = self.module(_in)
            e = _out['energy']
            if 'disp_energy' in _out:
                e = e + _out['disp_energy']
            if 'forces' not in _out:
                g = torch.autograd.grad([e.sum()], [coord])[0]
                assert g is not None
                f = -g
            else:
                f = _out['forces']
            
            _partial_c= _out['charges'] 
                
        coord.requires_grad_(False)
        #return e.to(torch.double), f
        return e.to(torch.double), f, _partial_c


class BatchOpt:
    """ Batch optimization of small molecules with neural network potentials."""

    def __init__(self, engrad_fn, coordinates, atomic_numbers, molecular_charge, batchsize_atoms=24576):
        """Args
            engrad_fn: torch.nn.Module with forward signature `forward(coordinates, atomic_numbers, molecular_charge) -> energy, forces`
            coordinates: np.array for torch.Tensor of shape (B, N, 3), in Angstrom
            atomic_numbers: np.array for torch.Tensor of shape (B, N)
            molecular_charge: np.array for torch.Tensor of shape (B, )
                where B is number for molecules, and N is number of atoms in the molecules.
            batchsize_atoms: will always try to run NNP model in batches. Batch size would be calculates as `floor(batchsize_atoms/(B*N))`
        """
        self.engrad_fn = engrad_fn
        device = next(engrad_fn.parameters()).device
        # convert input data to tensors and place on device
        self.data = dict(coord=coordinates, numbers=atomic_numbers, charge=molecular_charge)
        for k, v in self.data.items():
            self.data[k] = torch.from_numpy(v).to(device)
        # AIMNet does this internally. To be safe, convert to right dtype for ANI 
        self.data['coord'] = self.data['coord'].to(torch.float32)
        self.data['numbers'] = self.data['numbers'].to(torch.long)
        self.data['charge'] = self.data['charge'].to(torch.float32)  # yup, charge could be non-integer. But it must not be.
        self._natom = self.data['numbers'].shape[1]
        self.batchsize_atoms = batchsize_atoms
        # init masks for molecules
        self.purged_mask = torch.zeros_like(self.data['charge'], dtype=torch.bool)
        self.converged_mask = torch.zeros_like(self.data['charge'], dtype=torch.bool)
        # init energy tensor
        self._energy = torch.full_like(self.data['charge'], torch.inf, dtype=torch.float64)
        # init optimizer for all molecules
        self.optimizer = FIRE(*self.data['numbers'].shape, device)


    def _get_active_mask(self):
        return ~(self.converged_mask | self.purged_mask)

    def _calc_engrad(self, mask):
        _n = (mask.sum() * self._natom).item()
        if _n > self.batchsize_atoms:
            # evaluate model on batches
            #e, f = [], []
            e, f, pc = [], [], []
            
            _idx = torch.where(mask)[0]
            for batch_idx in _idx.split(int(np.ceil(self.batchsize_atoms / self._natom))):
                _inp = (self.data[k][batch_idx] for k in ('coord', 'numbers', 'charge'))
                _e, _f, _pc  = self.engrad_fn(*_inp)
                e.append(_e)
                f.append(_f)
                pc.append(_pc)
                
            e = torch.cat(e)
            f = torch.cat(f)  
            pc= torch.cat(pc)
             
        else:
            # we can do all at once
            _inp = (self.data[k][mask] for k in ('coord', 'numbers', 'charge'))
            #e, f  = self.engrad_fn(*_inp)
            e, f, pc  = self.engrad_fn(*_inp)
        
        #return e, f    
        return e, f, pc

    def _n_steps(self, n):
        # run n iterations of FIRE
        mask = self._get_active_mask()
        for _ in range(n):
            #e, f = self._calc_engrad(mask)
            e, f, pc = self._calc_engrad(mask)
            with torch.no_grad():
                dr = self.optimizer(f)
                self.data['coord'][mask] += dr  
                
        #return mask, e, f
        return mask, e, f, pc

    @torch.no_grad()
    def _convergence_check(self, mask, convergence_criteria, pre_convergence_criteria):
        # evaluate forces once again, since _n_steps ends with coord update op
        # since _n_steps supposed to be 20-50, overhead is low
        with torch.enable_grad():
            #e, f = self._calc_engrad(mask)
            e, f, pc = self._calc_engrad(mask)

        active_idx = torch.where(mask)[0]
        # check converged structures
        _f = f.pow(2).sum(dim=-1).sqrt()
        _f_rms = _f.pow(2).mean(dim=-1).sqrt()
        _f_max = _f.max(dim=-1)[0]
        # update current energies
        self._energy[active_idx] = e
        # check high energy pre-converged and converged
        converged_mask = (_f_rms < convergence_criteria['f_rms']) & (_f_max < convergence_criteria['f_max']) 
        if not converged_mask.any() and pre_convergence_criteria is not None:
            e_min = self._energy.min()
            d_e = e - e_min
            low_forces_mask = (_f_rms < pre_convergence_criteria['f_rms']) & (_f_max < pre_convergence_criteria['f_max'])
            low_forces_high_e_mask = low_forces_mask & (d_e > pre_convergence_criteria['d_e'])
        else:
            low_forces_high_e_mask = torch.zeros_like(converged_mask)
        
        # do housekeeping
        # global converged and purged masks
        if converged_mask.any():
            converged_idx = active_idx[converged_mask]
            # assert self.converged_mask[converged_idx].sum() == 0
            self.converged_mask[converged_idx] = True
        if low_forces_high_e_mask.any():
            purge_idx = active_idx[low_forces_high_e_mask]
            self.purged_mask[purge_idx] = True
        # update optimizer dimensions
        _opt_clean_mask = converged_mask | low_forces_high_e_mask
        if _opt_clean_mask.any():
            self.optimizer.clean(_opt_clean_mask)
        return e, f

    def run(self, convergence_criteria, pre_convergence_criteria=None, num_steps=None, n_micro_iter=30):
        """ Run optimization.
        `convergence_criteria` and optional `pre_convergence_criteria` should be a dict, with following keys:
            f_max: MAX force convergence criteria in eV/A. Reasonable default is 0.003
            f_rms: RMS force convergence criteria in eV/A. Reasonable default is 0.002
            d_e: energy window to keep structures, in kcal/mol. 
            At least one of `f_max` or `f_rms` must be given for 
        `pre_convergence_criteria` is used to eliminate almost-converged high-energy molecules.
        If None (default), this procedure will not be used. 
        Reasonable defaults could be 4x-6x of `convergence_criteria` for f_max and f_rms, and 8-16 kcal/mol for d_e.
        `num_steps`: number of FIRE steps to take.

        Returns tuple of numpy arrays for converged structures only:
            mol_idx: indexes of converged molecules from initial pool
            coordinates: in Angstrom
            atomic_numbers: 
            molecular_charge:
            energy: in kcal/mol
            forces: in eV/A
        """
        
        _b, _n = self.data['numbers'].shape
        now = datetime.now().strftime("%H:%M:%S")
        
        '''
        print(f'Starting batch optimization for {_b} molecules of {_n} atoms at {now}.')
        print('Convergence criteria:')
        print(f'  f_max: {convergence_criteria["f_max"]} eV/A')
        print(f'  f_rms: {convergence_criteria["f_rms"]} eV/A')
        if pre_convergence_criteria is not None:
            print('Pre-convergence criteria:')
            print(f'  f_max: {pre_convergence_criteria["f_max"]} eV/A')
            print(f'  f_rms: {pre_convergence_criteria["f_rms"]} eV/A')
            print(f'     dE: {pre_convergence_criteria["d_e"] * 23.06:.2f} kcal/mol')

        print('Checking if any molecules are already optimized.')
        '''
        
        mask = self._get_active_mask()
        e, f = self._convergence_check(mask, convergence_criteria, pre_convergence_criteria)
        self._print_stats(f)
        
        '''
        if (self.converged_mask | self.purged_mask).all():
            print('Nothing to do..')
        else:
            print(f'Go for {num_steps} steps!')
        '''
        
        istep = 0
        while not (self.converged_mask | self.purged_mask).all() and (istep < num_steps):
            t0 = perf_counter()
            #mask, e, f = self._n_steps(n_micro_iter)
            mask, e, f, pc = self._n_steps(n_micro_iter)
            
            e, f = self._convergence_check(mask, convergence_criteria, pre_convergence_criteria)
            istep += n_micro_iter
            '''
            print(f'#### Step {istep: 5d} ####')
            '''
            self._print_stats(f)
            t1 = perf_counter()
            '''
            print(f'{n_micro_iter} steps for {mask.sum().item()} molecules took {t1-t0:.2f} sec')
            '''

        now = datetime.now().strftime("%H:%M:%S")
        print(f'     Finished batch optimization for {_b} molecules of {_n} atoms at {now}.')

        return self.results()


    def _print_stats(self, f):
        n_tot = self.data['numbers'].shape[0]
        n_converged = self.converged_mask.sum().item()
        n_purged = self.purged_mask.sum().item()
        n_active = n_tot - (n_converged + n_purged)
        '''
        print(f'Converged: {n_converged} ({100*n_converged/n_tot:.1f}%)', end='')
        print(f'   Purged: {n_purged} ({100*n_purged/n_tot:.1f}%)', end='')
        print(f'   Active: {n_active} ({100*n_active/n_tot:.1f}%).')
        '''
        if n_active > 0:
            e_min = self._energy.min()
            '''
            print(f'Minimum energy: {e_min*23.06:.2f}')
            '''
            mask = self._get_active_mask()
            e_active = self._energy[mask] - e_min
            e_max, e_rms, e_mean = e_active.max().item(), e_active.pow(2).mean().sqrt(), e_active.mean()
            _f = f.pow(2).sum(-1).sqrt().max(dim=-1)[0]
            f_max, f_rms, f_mean = _f.max().item(), _f.pow(2).mean().sqrt().item(), _f.mean().item()
            '''
            print(f'For active molecules, max, RMS and mean relative energy: {e_max*23.06:.1f} {e_rms*23.06:.1f} {e_mean*23.06:.1f}')
            print(f'                      max, RMS and mean maximum forces:  {f_max:.3f} {f_rms:.3f} {f_mean:.3f}')
            '''

    def results(self):
        mask = self.converged_mask
        if mask.any():
            converged_idx = torch.where(self.converged_mask)[0].cpu().numpy()
            coord = self.data['coord'][self.converged_mask].cpu().numpy()
            numbers = self.data['numbers'][self.converged_mask].cpu().numpy()
            charge = self.data['charge'][self.converged_mask].cpu().numpy()
            #e, f = self._calc_engrad(mask)
            e, f, partial_c = self._calc_engrad(mask)
            
            e = e.detach().cpu().numpy() * 23.06
            f = f.detach().cpu().numpy()            
            partial_c = partial_c.detach().cpu().numpy() 
            
            return converged_idx, coord, numbers, charge, e, f, partial_c


####
#FROM AUTO3D

def padding_coords(lists, pad_value=0.0):
    lengths = [len(lst) for lst in lists]
    max_length = max(lengths)
    pad_length = [max_length - len(lst) for lst in lists]
    assert (len(pad_length) == len(lists))

    lists_padded = []
    for i in range(len(pad_length)):
        lst_i = lists[i]
        pad_i = [(pad_value, pad_value, pad_value) for _ in range(pad_length[i])]
        lst_i_padded = lst_i + pad_i
        lists_padded.append(lst_i_padded)
    return lists_padded


def padding_species(lists, pad_value=-1):
    lengths = [len(lst) for lst in lists]
    max_length = max(lengths)
    pad_length = [max_length - len(lst) for lst in lists]
    assert (len(pad_length) == len(lists))

    lists_padded = []
    for i in range(len(pad_length)):
        lst_i = lists[i]
        pad_i = [pad_value for _ in range(pad_length[i])]
        lst_i_padded = lst_i + pad_i
        lists_padded.append(lst_i_padded)
    return lists_padded
    
#####        
class get_aimnet_charges:
    def __init__(self, sdf_in,
                       fmax=0.003,
                       frms=0.002,
                       ecut=6.0,
                       pre_fmax=0.01,
                       pre_frms=0.005,
                       pre_ecut=12.0,
                       nstep=10000,
                       skip_pre_convergence_purge=True,
                       theory='b973c',
                       device=None):
    

       self.sdf_in=sdf_in
       self.fmax=fmax
       self.frms=frms
       self.ecut=ecut
       self.pre_fmax=pre_fmax
       self.pre_frms=pre_frms
       self.pre_ecut=pre_ecut
       self.nstep=nstep
       self.skip_pre_convergence_purge=skip_pre_convergence_purge
       self.theory=theory
       
       #self.sdf_out=self.sdf_in.split('.')[0]+'_opt.sdf'    
       
       if(device is None):
          self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
       #need to setting up device in here if given
    
    
    def load_model(self):
       #load aimnet model 
       root = os.path.dirname(os.path.abspath(__file__))
       #os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
       model_path=os.path.join(root,'aimnet_models') 
       if(self.theory=='b973c'): model_file='aimnet2_b973c_ens.jpt'
       else: model_file='aimnet2_wb97m-d3_ens.jpt' 
        
       aimnet_model=os.path.join(model_path,model_file)
       
       model = torch.jit.load(aimnet_model, map_location=self.device)
       for p in model.parameters():
           p.requires_grad_(False) 
           
       
       engrad_fn=EnGrad_AIMNet(model)    
                  
       return engrad_fn
           
    def run_settings(self):
       # create opt criteria dicts
       convergence_criteria = dict(f_rms=self.frms, f_max=self.fmax)
       if not self.skip_pre_convergence_purge:
           pre_convergence_criteria = dict(f_rms=self.pre_frms, f_max=self.pre_fmax, d_e=self.pre_ecut/23.06)
       else:
           pre_convergence_criteria = None
           
       return  convergence_criteria,pre_convergence_criteria   
               
    
    def get_arrays(self,mols):
    
       # create arrays
       #coord = np.array([[a.coords for a in mol.atoms] for mol in mols])
       #numbers = np.array([[a.atomicnum for a in mol.atoms] for mol in mols])
       charge = np.array([mol.charge for mol in mols])
       
       coord = [[a.coords for a in mol.atoms] for mol in mols]
       numbers = [[a.atomicnum for a in mol.atoms] for mol in mols]
       # check all molecules of same size!
       if(len(mols)!=1):
          if(len(set(len(mol.atoms) for mol in mols))!=1):
              coord_padded = padding_coords(coord, 0)
              numbers_padded = padding_species(numbers, 0)
              coord=coord_padded
              numbers=numbers_padded
       coord=np.array(coord)
       numbers=np.array(numbers)   
       
       return coord,numbers,charge
    
    def run(self):
       #print(self.sdf_in)
       # read all molecules as pybel.Molecule and get arrays
       if(type(self.sdf_in)==list):
          mols=[]
          for f in self.sdf_in:
              if f.split(".")[-1]=='pdb':
                 mol = list(pybel.readfile('pdb', f))
                 mols.append(mol[0])
              else:
                 mol = list(pybel.readfile('sdf', f))
                 mols.append(mol[0])
 
       else:       
          if self.sdf_in.split(".")[-1]=='pdb':
             mols = list(pybel.readfile('pdb', self.sdf_in))
          else:
             
             mols = list(pybel.readfile('sdf', self.sdf_in))
             #print("mols",mols)
           
       coord,numbers,charge=self.get_arrays(mols)

       #load model and define grad
       engrad_fn = self.load_model()
       #some run settings
       convergence_criteria,pre_convergence_criteria=self.run_settings()
       
              
       # run optimization
       fireball = BatchOpt(engrad_fn, coord, numbers, charge)
       results = fireball.run(convergence_criteria, pre_convergence_criteria, num_steps=self.nstep)
       if results is not None:
           #converged_idx, converged_coord, converged_numbers, converged_charge, e, f = results
           converged_idx, converged_coord, converged_numbers, converged_charge, e, f,partial_c = results
       else:
           sys.exit(1)
       
       
       partial_charges=[]
       #pdbouts=[]
       
       for idx,ener in enumerate(e):
           mol_idx = converged_idx[idx]
           mol = mols[mol_idx]
           pc=np.array(partial_c[idx]) 
           partial_charges.append(pc)
           mol.data['aimnet_charges'] = pc
           #molout=get_pdb_chg(mol,pc)
           #pdbouts.append(molout)

       
       """
       
       # write molecules
       #e_min = e.min()
       with open(sdf_out, 'w') as f_out:
           #for idx in np.argsort(e):
           for idx,ener in enumerate(e):
               #de = e[idx] - e_min
               #if de > ecut:
               #    break
               # replace coordinates, keep existing moleluar topology
               mol_idx = converged_idx[idx]
               mol = mols[mol_idx]
               for a, c in zip(mol.atoms, converged_coord[idx].tolist()):
                   a.OBAtom.SetVector(*c)
               mol.data['Energy'] = ener #e[idx]
               #mol.data['Relative energy'] = de
               _f = (f[idx] ** 2).sum(-1) ** 0.5
               mol.data['Max force'] = _f.max()
       
               pc=np.array(partial_c[idx])           
               mol.data['aimnet_charges'] = pc
               
               f_out.write(mol.write('sdf'))           
               get_pdb_chg(mol,pc)
               
               
       """      
           
              
       return partial_charges #,pdbouts
