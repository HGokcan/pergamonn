import numpy
import os

from ase import Atoms
from ase.constraints import FixAtoms
from ase.optimize import LBFGS,BFGS
from ase.io.trajectory import Trajectory

from ase_io_proteindatabank_mod import read_proteindatabank as readpdb
from pergamonn_utilities.utilities import write_pdb

from biopython_tools import sep_LP,compute_prot_charge

    
def get_fix_Patoms(atoms,res_seq,ligands):

       resno=[int(float(r)) for r in atoms.arrays['residuenumbers']]
       resname=atoms.arrays['residuenames']
       atomtype=atoms.arrays['atomtypes']

       backbones=['CA','C','N','O']

       indices=[]
       for i in range(len(atomtype)):
          if ( resname[i]=='HOH ' or 
               resno[i] not in res_seq or 
               (resno[i] in  res_seq and 
                resno[i] not in ligands and 
                atomtype[i] in backbones)      
             ):       
               indices.append(i)
  
       indices=numpy.array(indices)
       
       return indices


def ase_lbfgs(inpdb,
              res_seq,
              ligands,
              calculator,
              inpdbname=None,
              model='ani',
              fmaxin=0.03,
              keeptraj=False):

       aniatoms=[1,6,7,8,9,16,17]
       
       if(inpdbname is None):
          fname=inpdb.rsplit('.', 1)[0]
       else:
          fname=inpdbname
          
       minoutxyz=str(fname)+"_min.pdb"
       minlogfile=str(fname)+"_min.ase.log"
       
       atoms = readpdb(inpdb)   
  
       #check if model is ANI but atoms have non-ANI atoms like Br
       anumbers=atoms.arrays['numbers']
       can_handle=True
       if model=='ani':
          non_ani_atom = list(set(anumbers)-set(aniatoms))
          if(len(non_ani_atom)!=0): can_handle=False
       
       if(can_handle):          
          minatoms=atoms
          
          indices=get_fix_Patoms(minatoms,res_seq,ligands)      
          c = FixAtoms(indices)
          minatoms.set_constraint(c)              
            
          minatoms.set_calculator(calculator) 
          
          if(keeptraj):
            #get keep files parameter to define if traj and log
            trajfile=str(fname)+"_min.ase.trj"  
            #opt = LBFGS(minatoms,trajectory=trajfile,logfile=minlogfile)
            opt = BFGS(minatoms,trajectory=trajfile,logfile=minlogfile) 
          else:
            #opt = LBFGS(minatoms,logfile=minlogfile)  
            opt = BFGS(minatoms,logfile=minlogfile)

          opt.run(fmax=fmaxin)
             
          atoms.arrays['positions']=minatoms.arrays['positions']
          write_pdb(atoms,minoutxyz)
       
       return minoutxyz,can_handle
     
