import sys
import glob
import os
from rdkit.Chem import Draw
from rdkit.Chem import AllChem
from rdkit.Chem import Descriptors3D
from rdkit.Chem import Descriptors
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem import GetFormalCharge
from rdkit.Chem import rdchem
from rdkit.Chem import Lipinski
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Geometry import Point3D
from rdkit import Chem

import pandas as pd
import json
import io
import numpy as np

              
class mol_props_generator(object):

   def __init__(self,insdf=None):
        
       self.insdf=insdf
 
   def get_molecule_props(self,mol=None,nconfs=None): 

       props=dict()
       Narom=len(list(mol.GetAromaticAtoms()))
       Nheavy=mol.GetNumHeavyAtoms()
       aromatic_prop = Narom / Nheavy
       
       charge=GetFormalCharge(mol)  
       molWt=Descriptors.MolWt(mol)  
       NPR1=Descriptors3D.NPR1(mol)
       NPR2=Descriptors3D.NPR2(mol) 
       Naromatic_rings=Lipinski.NumAromaticRings(mol)
       Naliphatic_rings=Lipinski.NumAliphaticRings(mol)
       Nacceptor=Lipinski.NumHAcceptors(mol)
       Ndonor=Lipinski.NumHDonors(mol)
       
       Naliphatic_carbocycles=rdMolDescriptors.CalcNumAliphaticCarbocycles(mol)
       Naliphatic_heterocycles=rdMolDescriptors.CalcNumAliphaticHeterocycles(mol)
       Nrotatable=rdMolDescriptors.CalcNumRotatableBonds(mol)
       
       #bond types
       btypes=[]
       for b in range(mol.GetNumBonds()):
           btypes.append(mol.GetBondWithIdx(b).GetBondType().name.strip())
       
       Nsingleb=btypes.count('SINGLE')
       Ndoubleb=btypes.count('DOUBLE')
       Ntripleb=btypes.count('TRIPLE')
       Naromaticb=btypes.count('AROMATIC')  
       
       props['inchikey']=Chem.inchi.MolToInchiKey(mol)
       props['Formula']=CalcMolFormula(mol)
       props['smiles']=Chem.MolToSmiles(mol)
       props['charge']=charge
       props['N_conformers']=nconfs
       props['Nheavy']=Nheavy
       props['Nrotatable']=Nrotatable
       
       
       
       props['aromatic_prop']=aromatic_prop
       props['Naromatic_rings']=Naromatic_rings
       props['Naliphatic_rings']=Naliphatic_rings
       props['Naliphatic_heterocycles']=Naliphatic_heterocycles
       props['Naliphatic_carbocycles']=Naliphatic_carbocycles
              
       
       props['NPR1']=NPR1
       props['NPR2']=NPR2

              
       props['Nacceptor']=Nacceptor
       props['Ndonor']=Ndonor
       props['Nsingle_bonds']= Nsingleb   
       props['Ndouble_bonds']= Ndoubleb  
       props['Ntriple_bonds']= Ntripleb  
       props['Naromatic_bonds']= Naromaticb 
       props['molWt']=molWt

       return props

    
   def run(self): 


       suppl=Chem.SDMolSupplier(self.insdf,removeHs=False)
       conformers=[x for x in suppl]
       conf0=conformers[0]
       ligid=conf0.GetProp('_Name').rsplit('_', 1)[0]
       current_dict=self.get_molecule_props(mol=conf0,nconfs=len(conformers))

       return current_dict,ligid
       
       

              
          
      
 
