import sys
from openbabel import pybel
from rdkit import Chem

import warnings
warnings.filterwarnings("ignore")

#using ligands from the PDB files in test folders
Lfile=sys.argv[1]

def comp_chg(Lfile):

   ltype=Lfile.split('.')[1]

   if(ltype=='pdb'):
      for molecule in pybel.readfile("pdb", Lfile):
          lig_chg=molecule.charge  
          bchg=lig_chg

      mol=Chem.MolFromPDBFile(Lfile,removeHs=False)
      rchg=Chem.GetFormalCharge(mol)


   elif(ltype=='sdf'):
      for molecule in pybel.readfile("sdf", Lfile):
          lig_chg=molecule.charge  
          bchg=lig_chg

      suppl = Chem.SDMolSupplier(Lfile,removeHs=False)
      mol=suppl[0]
      rchg=Chem.GetFormalCharge(mol)
      
   return rchg,bchg