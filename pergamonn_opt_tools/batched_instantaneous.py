import torch
from torch import nn, Tensor
import numpy as np
from datetime import datetime
from time import perf_counter
import os
from openbabel import pybel

kcal2ev=1/23.06
hartree2ev = 27.211386245
ev2hatree=1/hartree2ev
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
        
        return e.to(torch.double), f, _partial_c


class BatchInst:
    """ Instantaneous energy and force calculation for small molecules with neural network potentials."""

    def __init__(self, engrad_fn, coordinates, atomic_numbers, molecular_charge, 
                       batchsize_atoms=24576, 
                       model="AIMNET"):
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
        self.mask = torch.ones_like(self.data['charge'], dtype=torch.bool)
        # init energy tensor
        #self._energy = torch.full_like(self.data['charge'], torch.inf, dtype=torch.float64)

        self.model=model
        
    def _calc_engrad(self, mask):
        _n = (mask.sum() * self._natom).item()
        if _n > self.batchsize_atoms:
            # evaluate model on batches
            #e, f = [], []
            e, f, pc = [], [], []
            _idx = torch.where(mask)[0]
            for batch_idx in _idx.split(int(np.ceil(self.batchsize_atoms / self._natom))):
                _inp = (self.data[k][batch_idx] for k in ('coord', 'numbers', 'charge'))
                _e, _f, _pc = self.engrad_fn(*_inp)
                e.append(_e)
                f.append(_f)
                pc.append(_pc)
            e = torch.cat(e)
            f = torch.cat(f)   
            pc= torch.cat(pc)
        else:
            # we can do all at once
            _inp = (self.data[k][mask] for k in ('coord', 'numbers', 'charge'))
            e, f,pc = self.engrad_fn(*_inp)
            
        return e, f,pc        

    def run(self):     
        if(self.model=="AIMNET"):
          with torch.enable_grad():
              e, f, partial_c = self._calc_engrad(self.mask)
        else:
          partial_c=torch.full_like(self.data['numbers'], 0.0, dtype=torch.float64)
          with torch.enable_grad():
              e, f = self._calc_engrad(self.mask)

        e = e.detach().cpu().numpy() * 23.06
        f = f.detach().cpu().numpy()
        partial_c = partial_c.detach().cpu().numpy()  
                                                
        return e,f,partial_c
           
########################

class batched_instantatenous(object):
    def __init__(self, in_f, device, config=None,
                       model_file=None,
                       calculator=None):
                       
        self.in_f = in_f
        self.in_model = "AIMNET"
        self.device = device
        self.config = config
        
        self.batchsize_atoms=24576
        self.model=None

        self.calculator=calculator
        self.model_file=model_file
            
    def run(self):

      if(self.config is not None):
          self.batchsize_atoms=self.config['batchsize_atoms']
          self.in_model=self.config['optimizing_engine']
                                 
      device = self.device
      if self.calculator is not None:
         model=self.calculator
         if(self.in_model == "AIMNET"): engrad_fn = EnGrad_AIMNet(model)
         else: engrad_fn = EnGrad_ANI(model)
          #NEED TO FIGURE OUT HOW TO DO THIS
      else:  
         
         root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
         model_path=os.path.join(root,'aimnet_models')
         
         if self.in_model == "AIMNET":
             if(self.model_file is None): self.model_file='b973c_cpcm_ens_f.jpt'
             self.model=os.path.join(model_path,self.model_file)
             #print("MODEL: ",self.model)                 
         if self.model.endswith('.info'):
             from torchani.models import BuiltinEnsemble
             info_file = self.model
             model = BuiltinEnsemble._from_neurochem_resources(info_file, periodic_table_index=True).to(device)
             for p in model.parameters():
                 p.requires_grad_(False)
             engrad_fn = EnGrad_ANI(model)
         else:
             model = torch.jit.load(self.model, map_location=device)
             for p in model.parameters():
                 p.requires_grad_(False) 
             engrad_fn = EnGrad_AIMNet(model)
     
      # read all molecules as pybel.Molecule
      inp_type=self.in_f.split('.')[-1]
      mols = list(pybel.readfile(inp_type, self.in_f))

      # create arrays
      coord = [[a.coords for a in mol.atoms] for mol in mols]
      numbers = [[a.atomicnum for a in mol.atoms] for mol in mols]
      charge = np.array([mol.charge for mol in mols])
      
      if(len(set(len(mol.atoms) for mol in mols)) !=1):
         #from auto3d
         if self.in_model == "AIMNET":
            coord_padded = padding_coords(coord, 0)
            numbers_padded = padding_species(numbers, 0)
         else:
            coord_padded = padding_coords(coord, 0)
            numbers_padded = padding_species(numbers, -1)
            
         coord=np.array(coord_padded)
         numbers=np.array(numbers_padded)

      else:
         coord=np.array(coord)
         numbers=np.array(numbers)

      instant_vals=BatchInst(engrad_fn, coord, numbers, charge, 
                             batchsize_atoms=self.batchsize_atoms,model=self.in_model)
                             
      e,f,partial_charges=instant_vals.run()
      #print(partial_charges)
      results=[]
      for idx in range(len(e)):
          mol = mols[idx]
          for a, c in zip(mol.atoms, coord[idx].tolist()):
              a.OBAtom.SetVector(*c)
          mol.data['E_tot'] = e[idx]*kcal2ev*ev2hatree

          _f = (f[idx] ** 2).sum(-1) ** 0.5
          mol.data['fmax'] = _f.max()
     
          _pc=np.array([partial_charges[idx][i] for i in range(len(mol.atoms))])
          #print(_pc)
          mol.data['partial_charges']=_pc

          results.append(mol)   

      return results



"""
import sys      
inp=sys.argv[1]
optimizer=batched_instantatenous(inp,'cpu')
results=optimizer.run()

fout=inp.split('.')[0]+'_result.'+inp.split('.')[1]

with open(fout, 'w') as f_out:
     for mol in results:
         f_out.write(mol.write(inp.split('.')[1]))

"""

