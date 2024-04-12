import sys
import os
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolTransforms
from rdkit.Chem import rdMolAlign

from rdkit.Chem import AllChem
from rdkit.Chem import rdDistGeom as molDG

#obtained from
#Auto3D :https://github.com/isayevlab/Auto3D_pkg/blob/main/src/Auto3D/utils.py
class get_unique_mols():

    def __init__(self,rdkitmols,crit=0.3,multimol=True):

       self.in_mols=rdkitmols
       self.crit=crit
       self.valid_mols=[]
       self.unique_mols=[]
       self.do_rms=multimol
       
       
    def check_connectivity(self,mol):
       """Check if there is a new bond formed or a bond broken in the molecule"""
       # Initialize UFF bond radii (Rappe et al. JACS 1992)
       # Units of angstroms 
       # These radii neglect the bond-order and electronegativity corrections in the original paper. Where several values exist for the same atom, the largest was used. 
       Radii = {1:0.354, 
                5:0.838, 6:0.757, 7:0.700,  8:0.658,  9:0.668,
                14:1.117, 15:1.117, 16:1.064, 17:1.044,
                32: 1.197, 33:1.211, 34:1.190, 35:1.192,
                51:1.407, 52:1.386,  53:1.382}
      
       atoms = [atom for atom in mol.GetAtoms()]
       n = len(atoms)
       for i in range(n):
           for j in range(i+1, n, 1):
               atom_i = atoms[i]
               atom_i_idx = atom_i.GetIdx()
               atomic_num_i = atom_i.GetAtomicNum()
               pos_i = mol.GetConformer().GetAtomPosition(atom_i_idx)
      
               atom_j = atoms[j]
               atom_j_idx = atom_j.GetIdx()
               atomic_num_j = atom_j.GetAtomicNum()
               pos_j = mol.GetConformer().GetAtomPosition(atom_j_idx)
      
               bond = mol.GetBondBetweenAtoms(atom_i_idx, atom_j_idx)
               reference_length = Radii[atomic_num_i] + Radii[atomic_num_j]
               if bond:
                   # make sure the bond is not broken
                   length = rdMolTransforms.GetBondLength(mol.GetConformers()[0], atom_i_idx, atom_j_idx)
                   if length > reference_length * 1.25:
                       return False
               else:
                   # make sure the bond is not formed
                   dist = np.linalg.norm(np.array(pos_i) - np.array(pos_j))
                   if dist < reference_length * 1.1:
                       return False
       return True

    def remove_similar(self,mols):    

       #Remove similar structures
       unique_mols = []
       for mol_i in mols:
           unique = True
           for mol_j in unique_mols:
               try:
                   # temperoray bug fix for https://github.com/rdkit/rdkit/issues/6826 
                   #removing Hs speeds up the calculation
                   rmsd = rdMolAlign.GetBestRMS(Chem.RemoveHs(mol_i), Chem.RemoveHs(mol_j))  
               except RuntimeError:
                   rmsd = 0
               if rmsd < self.crit:
                   unique = False
                   break
           if unique:
               unique_mols.append(mol_i)
               
       return unique_mols


    def run(self):  
    
       #first get only valid molecules
       for i,mol in enumerate(self.in_mols):
         if mol is not None:
           is_valid=self.check_connectivity(mol)
           if(is_valid):
              self.valid_mols.append(mol)
        
       if (self.do_rms):       
          #now remove duplicates
          self.unique_mols=self.remove_similar(self.valid_mols)
       else:
          self.unique_mols=self.valid_mols
          
       return self.unique_mols


#####################################################
#USE DISTANCE MATRIX, GENERATE REFERENCE AND BOND MATRICES    
class get_valid_mols(): 

    """
    # works with omega generated conformer 
    # didnt check isomers or rdkit or if there is no H in original SDF
    # 1. Generate an allowed distance matrix using UFF bond radii
    #     as reference distance matrix with the 1st conformer in
    #     SDF file. Since the topology of conformer of same molecule 
    #     should be same with omega 
    #     (as long as no isomers, and original molecule has H atoms already),
    #     we can generate this reference distance matrix only once.
    #     
    #     While we are at it, define a reference bond matrix using the topology.
    #     If two atoms are bonded according to rdkit, set bond matrix element to 1.
    #     If two atoms are not bonded according to rdkit, set bond matrix element to 0.
    #     Diagonals (same atom) are always 1
    #    
    # 2. Loop over conformers.
    #     1st compute distance matrix and using bond information  in
    #     reference bond matrix, compare this distance matrix to   
    #     reference distance matrix to check validity (clashes and broken bonds)
    #     
    # 3. Loop over valid conformers found with previous step and compute 
    #     heavy atoms rms (rdMolAlign.GetBestRMS, max=0.3A) and remove duplicates
    #         
    """
    def __init__(self,rdkitmols,crit=0.3,multimol=True):

       self.in_mols=rdkitmols
       self.ref_mol=rdkitmols[0]
       self.crit=crit
       self.valid_mols=[]
       self.unique_mols=[]
       self.do_rms=multimol
       
    def compute_ref_matrix(self):
        Radii = {1:0.354, 
                 5:0.838, 6:0.757, 7:0.700,  8:0.658,  9:0.668,
                 14:1.117, 15:1.117, 16:1.064, 17:1.044,
                 32: 1.197, 33:1.211, 34:1.190, 35:1.192,
                 51:1.407, 52:1.386,  53:1.382}
                 
        atoms = [atom for atom in self.ref_mol.GetAtoms()]
        n = len(atoms)
        ref_matrix=[]
        bond_matrix=[]
        for i in range(n):
            atom_i = atoms[i].GetAtomicNum()
            
            rd=[]
            bm=[]
            for j in range(n):
               atom_j = atoms[j].GetAtomicNum()
               reference_length = (Radii[atom_i] + Radii[atom_j])
               if(j==i): 
                  #if same atom 
                  #  set reference distance to 0
                  #  set it as bonded
                  rd.append(0.0)
                  bm.append(1)
                  
               elif(self.ref_mol.GetBondBetweenAtoms(atoms[i].GetIdx(), atoms[j].GetIdx())):
                  #if there is a bond between atoms 
                  #  set reference distance to allowed max distance
                  #  set it as bonded                 
                  rd.append(reference_length * 1.25)   
                  bm.append(1)
                  
               else:      
                  #if there is no bond between atoms 
                  #  set reference distance to allowed minimum distance
                  #  set it as bonded
                  rd.append(reference_length * 1.1)
                  bm.append(0)
               
             
            rd=np.array(rd)   
            ref_matrix.append(rd)   
            bond_matrix.append(np.array(bm))            
                                      
        return np.array(ref_matrix),np.array(bond_matrix)       
    
    
    def check_connectivity(self,ref_matrix,bond_matrix, mol):
    
        dm=AllChem.Get3DDistanceMatrix(mol)
        
        n=ref_matrix.shape[0]
        
        for i in range(n):
           for j in range(i+1, n, 1):          
               
               if (bond_matrix[i][j]==0 and  dm[i][j] < ref_matrix[i][j]):
                  #not bonded but they are closer than allowed minimum distance
                  return False
               elif (bond_matrix[i][j]==1 and  dm[i][j] > ref_matrix[i][j]):
                  #bonded but distance is higher than allowed maximum distance
                  return False
                          
        return True

   

    def remove_similar(self,mols):    

       #Remove similar structures
       unique_mols = []
       for mol_i in mols:
           unique = True
           for mol_j in unique_mols:
               try:
                   # temperoray bug fix for https://github.com/rdkit/rdkit/issues/6826 
                   #removing Hs speeds up the calculation
                   rmsd = rdMolAlign.GetBestRMS(Chem.RemoveHs(mol_i), Chem.RemoveHs(mol_j))  
               except RuntimeError:
                   rmsd = 0
               if rmsd < self.crit:
                   unique = False
                   break
           if unique:
               unique_mols.append(mol_i)
            
       return unique_mols


    def run(self):  
    
       #first get allowed reference distances matrix and bond matrix
       #using the first conformer in list of conformers of same molecule
       ref_matrix,bond_matrix=self.compute_ref_matrix()
    
       #check connectivity and get only valid molecules
       for i,mol in enumerate(self.in_mols):
         if mol is not None:
           is_valid=self.check_connectivity(ref_matrix,bond_matrix, mol)
           if(is_valid):
              self.valid_mols.append(mol)
           
       if (self.do_rms):       
          #now remove duplicates
          self.unique_mols=self.remove_similar(self.valid_mols)
       else:
          self.unique_mols=self.valid_mols
          
              
       return self.unique_mols
       
  
   
   
                        
              