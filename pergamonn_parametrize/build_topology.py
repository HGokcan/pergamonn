#@title **Building the new topology**:

#@markdown Select the program of your choice:

#program = "All" #@param ["All", "AMBER", "GROMACS", "OpenMM"]

from openff.toolkit.topology import Molecule, Topology
import parmed
from openmm import *
from openmm.app import *
from openmm.unit import *


import os,sys
import numpy as np
from rdkit.Chem import AllChem
from rdkit import Chem

from parmed.tools.checkvalidity import check_validity
from parmed.tools.exceptions import WarningList

#from get_aimnet_charges import get_aimnet_charges

             
def get_smiles(molfile):
    suppl=Chem.SDMolSupplier(molfile,removeHs=False)
    mol = [x for x in suppl][0] 
    smi=None
    if mol is not None:
       smi=Chem.MolToSmiles(mol)
       
    return smi,mol   

def get_liglib(mol2f,frcmodf):

    import subprocess as sp
    libf=frcmodf.split('.')[0]+".lib"
    t="source leaprc.gaff2 \n"
    t=t+"loadamberparams "+frcmodf+" \n"
    t=t+"ligand= loadmol2 "+mol2f+" \n"
    t=t+"check ligand \n"
    t=t+"saveoff ligand "+libf+" \n"
    t=t+"quit \n"
    
    in_file = open("tleap.in", 'w')
    in_file.write(t)
    in_file.close()
    p = sp.call('tleap -s -f tleap.in > tleap.log', shell=True)
    
    if(os.path.exists("leap.log")): os.remove('leap.log')
    if(os.path.exists("tleap.log")): os.remove('tleap.log')
    if(os.path.exists("tleap.in")): os.remove('tleap.in')
       


class new_topology:

    def __init__(self,infile,pdbfiles,savedir,
                      dict_params,
                      tor_ids,
                      registered_ff):

       self.infile=infile
       self.pdbfiles=pdbfiles
       
       sdirn='parametrized_topologies'
       self.savedir=os.path.join(savedir,sdirn)
       if (not os.path.exists(self.savedir)): os.mkdir(self.savedir)
       
       
       self.dict_params_list=dict_params
       self.datoms_list=tor_ids
       self.registered_ff=registered_ff
       fhead=self.infile.split('/')[-1].split('.sdf')[0]
       self.file_head=os.path.join(self.savedir,fhead)
      

    def generate(self):
  
       """
       molfname=self.infile.split('.sdf')[0]
       self.file_head=self.file_head
       """
       
       lig_pdbfile=self.pdbfiles[0]
       
       self.file_head=lig_pdbfile.split('.pdb')[0]
       lig_top=self.file_head+'.prmtop'
       lig_rst=self.file_head+'.rst7'
       lig_mol2=self.file_head+'.mol2'
        
       lig_outs=[lig_top,lig_rst,lig_mol2]
       for f in lig_outs: 
           if(os.path.exists(f)): os.remove(f)
       #read pdb to openmm
       lig_pdb = PDBFile(lig_pdbfile)
 
 
       integrator = LangevinIntegrator(300*kelvin, 1/picosecond, 0.002*picoseconds)
       #create system with forcefield
       lig_system = self.registered_ff.createSystem(lig_pdb.topology)
       #create structure for parmed
       parmed_structure = parmed.openmm.load_topology(lig_pdb.topology, lig_system, lig_pdb.positions, condense_atom_types=False)
    
       """
       #WRITE INITIAL FILES
       #FOR TEST, LATER COMMENT
       #we are saving topology, coordinate and pdb files
       #parmed_structure = parmed.openmm.load_topology(modeller.topology, lig_system, modeller.positions)
       parmed_structure.save(self.file_head+'_amber_0.prmtop', overwrite=True)
       parmed_structure.save(self.file_head+'_amber_0.inpcrd', overwrite=True)
       parmed_structure.save(self.file_head+'_amber_0.mol2', overwrite=True)
       """
       
 
     
       # Convert OpenMM System to a ParmEd structure.  
       #first we want to add all dihedrals we fitted
       #dih = [f for f in omm_system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
       #count = 0
       for idx,tors in enumerate(self.datoms_list):
           dict_params=self.dict_params_list[idx]
           a1=tors[0]
           a2=tors[1]
           a3=tors[2]
           a4=tors[3]
           

           #we first add new dihedrals so that we can keep dihedral number correct in context
           dih = [f for f in lig_system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
           count = 0        
           for k,v in dict_params.items():
              print(k,v)
              PK_IDIVF, PHASE, PN = v           
              dih.addTorsion(int(a1), int(a2), int(a3), int(a4), PN, math.radians(PHASE)*radians, PK_IDIVF*kilojoules_per_mole*4.184)
              count = count + 1
        
           #generate simulation context       
           simulation = Simulation(lig_pdb.topology,lig_system, integrator)
           simulation.context.setPositions(lig_pdb.positions)           

           #now set all those to zero
           dih = [f for f in lig_system.getForces() if isinstance(f, PeriodicTorsionForce)][0]

           for i in range(dih.getNumTorsions()):
              particle1, particle2, particle3, particle4, periodicity, phase, k = dih.getTorsionParameters(i)
              if particle2 == int(a2) and particle3 == int(a3):
                dih.setTorsionParameters(i, particle1, particle2, particle3, particle4, 0, 0, 0)
                dih.updateParametersInContext(simulation.context)
              elif particle2 == int(a3) and particle3 == int(a2):
                dih.setTorsionParameters(i, particle1, particle2, particle3, particle4, 0, 0, 0)
                dih.updateParametersInContext(simulation.context)
  
                    
           #now update values we found
           dih = [f for f in lig_system.getForces() if isinstance(f, PeriodicTorsionForce)][0]
           a = (dih.getNumTorsions() - 1) - count
           b = 0
           for k,v in dict_params.items():
              PK_IDIVF, PHASE, PN = v
              b = b + 1
              dih.setTorsionParameters(a+b, particle1, particle2, particle3, particle4, PN, math.radians(PHASE)*radians, PK_IDIVF*kilojoules_per_mole*4.184)
              dih.updateParametersInContext(simulation.context)

           #---------------------------------------
   
           #we are saving topology, coordinate and pdb files
           tor2wrt="_"+str(a1)+"_"+str(a2)+"_"+str(a3)+"_"+str(a4)
           self.file_head=self.file_head+tor2wrt

           lig_top=self.file_head+'.prmtop'
           lig_rst=self.file_head+'.rst7'
           lig_mol2=self.file_head+'.mol2'
           lig_frcmod=self.file_head+'.frcmod'
           lig_outs=[lig_top,lig_rst,lig_mol2,lig_frcmod]
           
           for f in lig_outs: 
               if(os.path.exists(f)): os.remove(f)
               
           parmed_structure = parmed.openmm.load_topology(lig_pdb.topology, lig_system, lig_pdb.positions, condense_atom_types=False)
                  
           parmed_structure.save(lig_top, overwrite=True)
           parmed_structure.save(lig_rst, overwrite=True)
           parmed_structure.save(lig_mol2, overwrite=True)
           
           
           amber_top = os.path.exists(lig_top)
           amber_crd = os.path.exists(lig_rst)           
           amber_mol2 = os.path.exists(lig_mol2)   
                      
           if (amber_top == True and amber_crd == True and amber_mol2==True):
               print("Successfully generated topology...")
               
           else:
               print("ERROR: Check your inputs! ")     
        
           #load topology & rst and check it, 
           #we will need to do it for frcmod
           p = parmed.load_file(lig_top,lig_rst)
           warning_log = WarningList(empty_msg=('%s looks OK to me!' % p))
           check_validity(p, sys.stdout)
           warning_log.dump(sys.stdout)
           
           print("%-5s %5s"%('ATOM',"CHG"))
           for i,a in enumerate(p.atoms):
               print("%-4s %6.4f"%(a.atom_type.name,a.charge)) 

           params=parmed.tools.listParms(p) 
           dihs=p.dihedrals
           for i,d in enumerate(dihs):
               atoms_idx=[d.atom1.idx,d.atom2.idx,d.atom3.idx,d.atom4.idx]
               if(atoms_idx==[6,7,8,9]):
                  print(atoms_idx,d)
               #print(d)
          #/Users/gokcan/opt/anaconda3/envs/pergamonn/lib/python3.12/site-packages/parmed/parameters.py line 286
           #save frcmod
           parmed.tools.writeFrcmod(p, lig_frcmod).execute()
           get_liglib(lig_mol2,lig_frcmod)
                     
           

     
           #-------------------------------------------------------------------

            
              