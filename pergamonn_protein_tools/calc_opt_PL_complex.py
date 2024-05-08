import os
import sys
import glob
import numpy as np
from openbabel import pybel
import torch
from copy import copy, deepcopy


import warnings
warnings.filterwarnings("ignore")

from ase import Atoms
from ase.io import read, write
from ase.constraints import FixAtoms
from ase.optimize import LBFGS,BFGS


from pergamonn_protein_tools.get_prot_in_box import get_prot_in_box
from pergamonn_utilities.utilities import write_pdb
from pergamonn_utilities.utilities import start_box_dict
from pergamonn_utilities.biopython_tools import compute_prot_charge
from pergamonn_utilities.ase_io_proteindatabank_mod import read_proteindatabank as readpdb
     
class opt_PL_complex:

  def __init__(self,pocket_min_config=None,
                    prot_pdb=None, ligands_sdf=None, prot_fname=None,
                    use_substruct=True,substruct_cutoff=8.0,
                    is_sphere=True,box_info_dict=None,
                    rcut=3.0,
                    add_chg=0,
                    calculator=None,
                    fmax=0.01,
                    model='aimnet',
                    savedir='pocket_min',
                    keep_aselogs=False):
      
     
     if(pocket_min_config is None and 
        (prot_pdb is None or ligands_sdf is None or prot_fname is None)): 
          
         print('Please provide required configuration file with protein pdb, ligand sdf, and protein name', file=sys.stdout , flush=True) 
         print('or provide required fields directly', file=sys.stdout , flush=True)
         sys.exit(-1)
         
     elif(pocket_min_config is None):        
          pocket_min_config={'prot_pdb': prot_pdb,
                             'ligands_sdf': ligands_sdf,
                             'prot_fname': prot_fname,
                             'use_substruct': use_substruct,
                             'substruct_cutoff': substruct_cutoff, 
                             'is_sphere': is_sphere,
                             'box_info_dict': box_info_dict,
                             'rcut': rcut,
                             'add_chg': add_chg,
                             'calculator': calculator,
                             'fmax': fmax,                            
                             'model': model, 
                             'savedir': savedir,                           
                             'keep_aselogs': keep_aselogs,
                             'keep_het': None,
                             'extra_charge':0} 
                            
                
     self.protpdb=pocket_min_config['prot_pdb']
     self.ligsdf=pocket_min_config['ligands_sdf']
     self.pname=pocket_min_config['prot_fname']
     
     self.use_substruct=pocket_min_config['use_substruct']
     self.substruct_cutoff=pocket_min_config['substruct_cutoff']
     self.is_sphere=pocket_min_config['is_sphere']
     
     if(box_info_dict is None):
        self.box_info_dict=start_box_dict([[self.pname]])
     else:  
       self.box_info_dict=pocket_min_config['box_info_dict']
  
     self.rcut=pocket_min_config['rcut']
     self.add_chg=pocket_min_config['add_chg']
     
     self.prot_charge=compute_prot_charge(self.protpdb)+int(self.add_chg)  
     
     self.model=pocket_min_config['model']
     
     self.fmax=pocket_min_config['fmax']

     self.extra_charge=pocket_min_config['extra_charge']
     self.keep_het=pocket_min_config['keep_het']
     
     if(pocket_min_config['calculator'] is None):
        #FOR CPCM NB MODEL
        if(self.model=='aimnet'):
           get_models=get_calculator(self.model,
                                     sol_model_name='b973c_cpcm',
                                     gas_model_name='b973c',
                                     egas=False,
                                     isensemble=True,
                                     model_no=0,
                                     is_qbc=False,
                                     is_NB=True)  

           calculators,model_file_names=get_models.run()
           self.calculator=calculators[0]
        
        #need for ani
        #if(self.model=='aimnet'):
        
        
     else: 
        self.calculator=pocket_min_config['calculator']
      
              
     self.savedir=pocket_min_config['savedir']
     self.keep_aselogs=pocket_min_config['keep_aselogs']
     
     self.aniatoms=[1,6,7,8,9,16,17]
     self.ev2Eh=0.036749844
     self.Eh2kcal=627.51



  def get_protein_pdb_arrays(self,p_atoms,p_numbers,pa_symb,pl_atoms_positions):
  
     pa=p_atoms.arrays['numbers']
     #pb=p_atoms.arrays['occupancy']
     pc=p_atoms.arrays['bfactor']
     pd=p_atoms.arrays['residuenames']
     pe=p_atoms.arrays['atomtypes']
     pf=p_atoms.arrays['residuenumbers']
     pg=p_atoms.arrays['chainid']
     ph=p_atoms.arrays['type_atm']
     pk=pa_symb #p_atoms.get_chemical_symbols()
     p_positions=pl_atoms_positions[:len(p_numbers)] #protein  

     
     return pd,pf,pe,pk,pa,p_positions,pg,ph,pc

  def get_ligand_pdb_arrays(self,l_atoms,l_numbers,pl_numbers,
                                 l_start,bfact,res_start,chain,
                                 pl_atoms_positions):
     
     la= np.array([l for i,l in enumerate(l_numbers)])
     #lb= np.array([pb[-1] for i,l in enumerate(l_numbers)])
     lc= np.array([bfact for i,l in enumerate(l_numbers)]) 
     ld=np.array(['LIG' for i in l_numbers])
     le=l_atoms.get_chemical_symbols()
     
     l0= int(float(res_start))+1 
     lf=np.array([l0 for i in le])
     
     lg= np.array([chain for i,l in enumerate(l_numbers)])
     lh= np.array(['HETATM' for i,l in enumerate(l_numbers)])
     lk=le
     
     l_positions= pl_atoms_positions[l_start:len(pl_numbers)] 
     
     return ld,lf,le,lk,la,l_positions,lg,lh,lc
     
       
  def get_complex_pdb_arrays(self,p_atoms,l_atoms,pl_atoms,
                                  p_numbers,l_numbers,pl_numbers,l_start,
                                  pa_symb,positions):


     pd,pf,pe,pk,pa,p_positions,pg,ph,pc=self.get_protein_pdb_arrays(p_atoms,p_numbers,
                                                                     pa_symb,positions)
                                                                                                                               
     ld,lf,le,lk,la,l_positions,lg,lh,lc=self.get_ligand_pdb_arrays(l_atoms,l_numbers,pl_numbers,
                                                                    l_start,pc[-1],pf[-1],
                                                                    pg[-1],positions)

     pla=np.hstack((pa,la))
     #plb=np.hstack((pb,lb))
     plc=np.hstack((pc,lc))
     pld=np.hstack((pd,ld))
     ple=np.hstack((pe,le))
     plf=np.hstack((pf,lf))
     plg=np.hstack((pg,lg))
     plh=np.hstack((ph,lh))
     plk=np.hstack((pk,lk))
     
     
     myarr=pld,plf,ple,plk,pla,positions,plg,plh,plc
          
     return myarr   
       
     
  
  def run_opt(self,atoms,charge,
                   minlogfile='min.aselog',
                   fix_indices=None):
  
     #set-up charge for aimnet
     if(self.model=='aimnet'):
        self.calculator.do_reset()   
        self.calculator.set_charge(float(charge))
                                  
     #define positional constraints and set calculators for atoms
     if(fix_indices is not None):
        c = FixAtoms(fix_indices)                         
        atoms.set_constraint(c)     
                    
     atoms.set_calculator(self.calculator) 
     #opt = LBFGS(atoms,logfile=minlogfile)  
     opt = BFGS(atoms,logfile=minlogfile)

     #print('  optimizing protein-ligand-complex...') 
     opt.run(fmax=self.fmax)
     
     return atoms
               
  def get_pl_atoms(self,pdbfile,pybel_mol):

     #protein atoms
     p_atoms=readpdb(pdbfile) #newprot
     
     p_positions=p_atoms.arrays['positions']
     p_numbers=p_atoms.arrays['numbers']
     #----------------------------------------------------------------
     
     #ligand atoms
     #l_start=len(p_numbers)   
     l_positions = np.array([np.array(a.coords) for a in pybel_mol.atoms]) 
     l_numbers = np.array([np.int64(a.atomicnum) for a in pybel_mol.atoms]) 
     l_atoms=Atoms(numbers=l_numbers,positions=l_positions)
     #----------------------------------------------------------------
     
     #create pl atoms
     pl_positions=np.vstack((p_positions,l_positions))
     pl_numbers=np.hstack((p_numbers,l_numbers))
     pl_atoms=Atoms(numbers=pl_numbers,positions=pl_positions)
     #----------------------------------------------------------------
     
     out_atoms=[p_atoms,l_atoms,pl_atoms]
     out_numbers=[p_numbers,l_numbers,pl_numbers]
     
     return  out_atoms, out_numbers                        

  def sep_pl_atoms(self,pl_atoms,pl_numbers,
                        p_numbers,
                        l_numbers,l_start):
                        
     #get final positions
     pl_positions=pl_atoms.arrays['positions'] #complex
     p_positions=pl_atoms.arrays['positions'][:len(p_numbers)] #protein
     l_positions=pl_atoms.arrays['positions'][l_start:len(pl_numbers)] #ligand
     
     #redefine protein and ligand atoms using updated positions
     p_atoms=Atoms(numbers=p_numbers,positions=p_positions)              
     l_atoms=Atoms(numbers=l_numbers,positions=l_positions) 
 
     return p_atoms,l_atoms
                                                  
  def run(self):
      
        out_pdb_files=[]
        out_ligand_files=[]

        if(self.use_substruct):
           
           
           print("Extracting substucture...\n", file=sys.stdout , flush=True)
           #Extract substructure
           prot_selector=get_prot_in_box(self.ligsdf,self.protpdb,
                                         self.substruct_cutoff,
                                         box_info_dict=self.box_info_dict,
                                         is_sphere=self.is_sphere,
                                         extract=True,
                                         keep_het=self.keep_het)  
                                       
                                                                                                           
           newpdb,het_in_box=prot_selector.prot_in_box()
           if(not het_in_box): self.add_chg=0
           #print('het_in_box:',het_in_box,self.add_chg)
           
           dest_pdb=os.path.join(self.savedir,newpdb.split('/')[-1])

           os.rename(newpdb,dest_pdb)
           self.protpdb=dest_pdb
           #print('self.protpdb',self.protpdb) 
           #import shutil
           #df='SUB.pdb'
           #shutil.copy(self.protpdb,df)

           pname=self.pname.split('_protein')[0]
           self.pname=pname
           
           self.prot_charge=compute_prot_charge(self.protpdb)+int(self.add_chg)
           
           #self.prot_charge=compute_prot_charge(self.protpdb)
           #if(het_in_box): self.prot_charge=self.prot_charge+int(self.add_chg)
           #else: self.add_chg=0
           
           #print('self.prot_charge after',self.prot_charge)
        
        print("Finding which atoms will be frozen...", file=sys.stdout , flush=True)
        prot_selector=get_prot_in_box(self.ligsdf,self.protpdb,self.rcut,
                                      box_info_dict=self.box_info_dict,
                                      is_sphere=self.is_sphere,
                                      extract=False,
                                      keep_het=self.keep_het)
                                      
        prot_atoms_in_box,prot_atoms_out_box,newprot,pa_symb,free_res=prot_selector.prot_in_box()
        #import shutil
        #df='NEWPROT.pdb'
        #shutil.copy(newprot,df) 
        #------------------------------------------------------------------------
        #loop through ligands for protein-ligand complex calculations
        
        mols = list(pybel.readfile('sdf', self.ligsdf))
        
        for i,mol in enumerate(mols):
            
           #get information needed for calculations
           if(mol.title is not None):
              ligname=mol.title
           else:
              ligname=str(i)  
              
           dict_key=pname+"_"+ligname
           
           print("  Ligand: %15s"%(ligname), file=sys.stdout , flush=True)
           p_chg=float(self.prot_charge)
           l_chg=float(mol.charge) 
           pl_chg=p_chg+l_chg
           
         
           anumbers=[a.atomicnum for a in mol.atoms]
           can_handle=True
           if self.model=='ani':
              non_ani_atom = list(set(anumbers)-set(self.aniatoms))
              if(len(non_ani_atom)!=0): can_handle=False     
                    
           if(can_handle): 
           
             #print('  Computing initial energies')
             #first get ase atoms
             out_atoms,out_numbers=self.get_pl_atoms(newprot,mol)

             p_atoms=out_atoms[0]
             l_atoms=out_atoms[1]
             pl_atoms=out_atoms[2]
             p_numbers=out_numbers[0]
             l_numbers=out_numbers[1]
             pl_numbers=out_numbers[2]
             
             l_start=len(p_numbers)
             p_atom_0=p_atoms.copy()

             #----------------------------------------------------------------
             #Perform optimization with ase
             print('  Performing optimization for pocket...', file=sys.stdout , flush=True)

             strip_str="_"+ligname+"_min"
             fpdb=self.protpdb.split('.')[0].split('/')[-1].split(strip_str)[0].split('_capped')[0]
             #print('fpdb',fpdb)
             fname=fpdb+"_"+ligname+"_min.aselog" 
             minlogfile=os.path.join(self.savedir, fname)
                                            
             pl_atoms=self.run_opt(pl_atoms, pl_chg, minlogfile=minlogfile,
                                   fix_indices=prot_atoms_out_box)     


             #get final positions
             p_atoms,l_atoms=self.sep_pl_atoms(pl_atoms,pl_numbers,
                                               p_numbers,
                                               l_numbers,l_start)  

                
             #dump protein         
             strip_str="_"+ligname+"_min"
             fpdb=self.protpdb.split('.')[0].split('/')[-1].split(strip_str)[0].split('_capped')[0]

             fname=fpdb+"_"+ligname+"_min.pdb" 
             minoutpdb=os.path.join(self.savedir, fname)
    
             p1,p2,p3,p4,p5,p6,p7,p8,p9=self.get_protein_pdb_arrays(p_atom_0,p_numbers,pa_symb,
                                                                    pl_atoms.arrays['positions'])
                       
             myarr=[p1,p2,p3,p4,p5,p6,p7,p8,p9]                                                                                 
             write_pdb(p_atoms,minoutpdb,myarray=myarr)
             out_pdb_files.append(minoutpdb)
             
             
             #dump ligand
             strip_str="_"+ligname+"_min"
             fsdf=self.ligsdf.split('.')[0].split('/')[-1].split(strip_str)[0]
             fname=fsdf+"_"+ligname+"_min.sdf" 
             lsdf_out=os.path.join(self.savedir, fname)             
                         
             l_opt_coords=list([tuple(x) for x in l_atoms.arrays['positions']])  
             for atom, c in zip(mol.atoms, l_opt_coords):
                       atom.OBAtom.SetVector(*c)
             with open(lsdf_out, 'a') as fout:
                  fout.write(mol.write('sdf'))  
                  
             out_ligand_files.append(lsdf_out)                                                
             #----------------------------------------------------------------

 
        os.remove(newprot)

                         
        print("%s\n"%('='*90), file=sys.stdout , flush=True) 
                        
        return out_pdb_files,out_ligand_files,self.add_chg                       
                        
                        
