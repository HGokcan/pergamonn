import os
import sys
import glob
import pickle
import json
import io
import yaml
import shutil
import numpy as np

import warnings
warnings.filterwarnings("ignore")
from openbabel import pybel

from rdkit import Chem

from pergamonn_utilities.utilities import start_dict

from ase import Atoms
from ase.io import read, write
from ase.vibrations import Vibrations
from ase.thermochemistry import IdealGasThermo

from pergamonn_utilities.ase_io_proteindatabank_mod import read_proteindatabank as readpdb
from pergamonn_opt_tools.local_min_batched import local_min_finder
from pergamonn_opt_tools.restrained_min_performer import perform_restrained_minimization
from pergamonn_protein_tools.calc_opt_PL_complex import opt_PL_complex
from aimnet_models.get_calculators import get_calculator
from pergamonn_opt_tools.batched_instantaneous import batched_instantatenous
                   
def print_header(config_dict):

    print("""
┬  ┬┌─┐┌─┐┌┐┌┌┬┐  ┌┐ ┬┌┐┌┌┬┐┬┌┐┌┌─┐  ┌─┐┌┐┌┌─┐┬─┐┌─┐┬ ┬
│  ││ ┬├─┤│││ ││  ├┴┐││││ │││││││ ┬  ├┤ │││├┤ ├┬┘│ ┬└┬┘
┴─┘┴└─┘┴ ┴┘└┘─┴┘  └─┘┴┘└┘─┴┘┴┘└┘└─┘  └─┘┘└┘└─┘┴└─└─┘ ┴ 
    """, file=sys.stdout , flush=True) 
    print('---------------------------------------------------------------------------------',file=sys.stdout , flush=True)    
    print("\n\n",file=sys.stdout , flush=True)
    for key,val in config_dict.items():
        print('%-30s : %-50s'%(str(key),str(val)),file=sys.stdout , flush=True)
    print('\n',file=sys.stdout , flush=True)    
    print('---------------------------------------------------------------------------------',file=sys.stdout , flush=True)    
    print("\n\n",file=sys.stdout , flush=True)
          
class calc_binding_ener:

  #def __init__(self,settings,config):
  def __init__(self,settings):         
            
      #self.config=config
      self.strain_dicts=[]
      self.settings=settings
      self.model_names=None
      
      self.calculator_solv=None
      self.calculator_gas=None
      self.calculator_solv_nb=None
      self.nb_model_file_name=None
      
      self.ligand_files_0=self.settings.ligfiles
      self.ligand_files_1=[]
      
      self.batch_config=None
      self.local_min_dicts=[]
      self.model_file_names=[]
      
      
      hartree2ev = 27.211386245988
      self.ev2Eh=1/hartree2ev
      self.Eh2kcal=627.51

  def get_print_config(self):
      print_config=dict()
      print_config['protein']=[f.split('/')[-1] for f in self.settings.pdbfiles]
      print_config['ligands']=[f.split('/')[-1] for f in self.settings.ligfiles]

      print_config['gas model']=self.model_file_names[1] #self.settings.nnp+'-'+self.model_names[1]
      
      if(not self.settings.only_inter):
         print_config['solvent model']= self.model_file_names[0] #self.settings.nnp+'-'+self.model_names[0]
         print_config['restrained min fmax']=self.settings.restrain_config['fmax']
         print_config['unrestrained min fmax']=self.settings.batch_config['fmax']
         print_config['unrestrained min frms']=self.settings.batch_config['frms']
       
      print_config['optimize pocket']= self.settings.opt_in_pocket      
      if(self.settings.opt_in_pocket):
         print_config['model for pocket minimization']=self.nb_model_file_name
         print_config['pocket min fmax']= self.settings.fmax_pocket
         print_config['spherical selection']=self.settings.sphere
         print_config['cutoff for frozen atoms']=self.settings.cutoff
         if(self.settings.use_substruct):
            print_config['use substructure']=self.settings.use_substruct
            print_config['substructure selection cutoff']=self.settings.substruct_cutoff
            

      print_config['isensemble']=self.settings.isensemble
      if(not self.settings.isensemble):
         print_config['gas model no']=self.settings.model_no
         
      print_config['output json']=self.settings.jsonfile.split('/')[-1]
      if(self.settings.logger_f is not None):
          print_config['logfile']=self.settings.logger_f
      print_config['output dir']=self.settings.savedir.split('/')[-1]
      
      if(self.settings.opt_in_pocket):
         wdir=self.settings.savedir.split('/')[-1]+'/'+self.settings.restrain_config['bound_dir'].split('/')[-1]
         print_config['restrain min dir']=wdir
         if(not self.settings.only_inter):
            wdir=self.settings.savedir.split('/')[-1]+'/'+self.settings.batch_config['local_dir'].split('/')[-1]
            print_config['local min dir']=wdir


      return print_config
      
      
  def update_sdf(self,infile):

      #1st update sdf with inchikeys
      suppl=Chem.SDMolSupplier(infile,removeHs=False)
      mols=[x for x in suppl]
      for mol in mols:
          if(mol is not None):
              ikey=Chem.inchi.MolToInchiKey(mol)
              mol.SetProp('inchikey',ikey)

      #write new mols

      outsdf=infile.split('.')[0]+"_updated.sdf"
      if(os.path.exists(outsdf)): os.remove(outsdf)
      with Chem.SDWriter(outsdf) as f:
          for mol in mols:
               f.write(mol)

      return outsdf
      
             
  def nnp_calculators(self,calc_config):
  
      
      
      is_NB=calc_config['is_NB']           #True for binding, False for strain
      egas=calc_config['egas']             #self.settings.egas
      isensemble=calc_config['isensemble'] #self.settings.isensemble
      is_qbc=calc_config['is_qbc']         #self.settings.do_qbc
      
      
      get_models=get_calculator(self.settings.nnp,
                                sol_model_name=self.settings.sol_model_name,
                                gas_model_name=self.settings.gas_model_name,
                                egas=egas,
                                isensemble=isensemble,
                                model_no=self.settings.model_no,
                                is_qbc=is_qbc,
                                is_NB=is_NB)  

      calculators,self.model_file_names=get_models.run()
      
      self.calculator_solv=calculators[0]
      if(len(calculators)==2):self.calculator_gas=calculators[1]
      elif(len(calculators)>2): self.calculator_gas=calculators[1:]
      self.model_names=[self.settings.sol_model_name,self.settings.gas_model_name]   
      return self.model_file_names
  
  def bound_computer(self):
        """
        # PERFORM RESTRAINED MINIMIZATION FOR BOUND CONFORMATION
        #    we will loop over ligands and perform restrained minimization
        #    this is mainly because we do not yet have a batch optimizer
        #    that can apply torsional constrains
        """    
        restrain_min=perform_restrained_minimization(in_config=self.settings.restrain_config)
        bound_dict,_minmols,invalid_molnames=restrain_min.run() 

        if(len(_minmols)!=0): 
           no_error=True
           ligdir=self.settings.restrain_config['bound_dir']
        
           file_tail='_restrained_min.sdf'
           f=self.settings.restrain_config['in_sdf'].split('/')[-1].split('.')[0]+file_tail
        
           ligf=ligdir+'/'+f
           ligdir_path=os.path.abspath(os.path.join(ligf, os.pardir))
           ligfiles=ligdir_path+'/'+f
        

        else:
           no_error=False


        return ligfiles,bound_dict,no_error
        
        

  def local_computer(self,infile):
      #return ligfiles
      """
      # FIND LOCAL MINIMA WITH BATCH OPTIMIZER
      """    
      local_finder=local_min_finder(infile,
                                    in_config=self.settings.batch_config,
                                    model_file=self.model_file_names[0],
                                    pad_tensors=True)
      local_dict=local_finder.run()
      
      ligdir=self.settings.batch_config['local_dir']
      
      file_tail='_local_min.sdf'
      #print(self.settings.batch_config['in_sdf'])
      f=self.settings.batch_config['in_sdf'].split('/')[-1].split('.')[0]+file_tail
        
      ligf=ligdir+'/'+f
      ligdir_path=os.path.abspath(os.path.join(ligf, os.pardir))
      ligfiles=ligdir_path+'/'+f
        
      #log files
      logtail=infile.split('/')[-1].split('.')[0]
      logf='batchopt_'+logtail+'.log'
      logdest=ligdir+'/'+logf
      os.rename(logf,logdest)
      
      """
      ligfiles=[]
      
      for f in glob.glob1(ligdir,"*.sdf"):
          ligf=ligdir+'/'+f
          ligdir_path=os.path.abspath(os.path.join(ligf, os.pardir))
          ligfiles.append(ligdir_path+'/'+f)    

      """
      
      return ligfiles,local_dict
        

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

  def get_pl_atoms(self,pdbfile,pybel_mol=None):

     #protein atoms
     p_atoms=readpdb(pdbfile) #newprot
     
     p_positions=p_atoms.arrays['positions']
     p_numbers=p_atoms.arrays['numbers']
     if(pybel_mol is None):
        return p_atoms,p_numbers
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
           
  def run_sp_gas(self,atoms,charge):  

     energies=[]

     #set-up charge for aimnet
     if(self.settings.nnp=='aimnet'):
          if(type(self.calculator_gas)==list):
            for m in range(len(self.calculator_gas)):
               self.calculator_gas[m].do_reset()
               self.calculator_gas[m].set_charge(float(charge))
          else:
            self.calculator_gas.do_reset()
            self.calculator_gas.set_charge(float(charge))
        
     if(type(self.calculator_gas)==list):
        for m in range(len(self.calculator_gas)):
            atoms.set_calculator(self.calculator_gas[m])
            energy_gas=(atoms.get_potential_energy())*self.ev2Eh
            energies.append(energy_gas)
               
     else:
        atoms.set_calculator(self.calculator_gas)
        energy_gas=(atoms.get_potential_energy())*self.ev2Eh
        energies.append(energy_gas)
        
     return energies
  
  def get_interaction(self,ligfiles):

      in_fnames=[]
      
      for i,ligsdf in enumerate(ligfiles): 
      
          #ligsdf=tyk2_ligands_updated_strain/min_bound/tyk2_ligands_updated_restrained_min.sdf
          #bace_ligands_CAT-13n_min.sdf
          lhead=ligsdf.split('/')[-1].split('.')[0].split("_ligands")[0] #bace
          ltail=ligsdf.split('/')[-1].split('.')[0].split("_ligands")[1].split('_restrained_min')[0] #_CAT-13n_min
          #print(ltail)
          pfname=lhead+"_protein"+ltail+".pdb"
          pfile=os.path.join(self.settings.pdbdir, pfname)
          in_fnames.append([pfname,pfile,ligsdf])

      #print('in_fnames',in_fnames,file=sys.stdout)
      inter_dict=start_dict(in_fnames,
                              add_chg=self.settings.add_chg,
                              calc_gas=self.settings.egas,
                              model_names=self.model_names,
                              do_qbc=self.settings.do_qbc)

      #for kk,vv in  inter_dict.items():
      #    print(kk,vv,file=sys.stdout)
          
          
      prev_pdb=''    
      for i,pl in enumerate(in_fnames):
          pname=pl[0].split('_protein')[0]
          protpdb=pl[1]
          ligsdf=pl[2]
      
          mols = list(pybel.readfile('sdf', ligsdf))

          if(i==0): protE=None
          
          #get information needed for calculations
          for i,mol in enumerate(mols):

            if(mol.title is not None):
               ligname=mol.title
            else:
               ligname=str(i)  
           
            #dict_key=pname+"_"+ligname #previous
            if('_'.join(pname.split('_')[1:])==ligname) : 
               dict_key= pname#.split('_')[0]#protname
            else: 
               dict_key=pname+"_"+ligname
            
            
            print("  Ligand: %15s"%(ligname),file=sys.stdout , flush=True)
            p_chg=float(inter_dict[dict_key]["protein_charge"])
            l_chg=float(inter_dict[dict_key]["ligand_charge"])         
            pl_chg=p_chg+l_chg             

            anumbers=[a.atomicnum for a in mol.atoms]
            can_handle=True
            if self.settings.nnp=='ani':
               non_ani_atom = list(set(anumbers)-set(self.aniatoms))
               if(len(non_ani_atom)!=0): can_handle=False     


            if(can_handle): 
              #first get ase atoms
              out_atoms,out_numbers=self.get_pl_atoms(protpdb,pybel_mol=mol)

              p_atoms=out_atoms[0]
              l_atoms=out_atoms[1]
              pl_atoms=out_atoms[2]
              p_numbers=out_numbers[0]
              l_numbers=out_numbers[1]
              pl_numbers=out_numbers[2]
          
              l_start=len(p_numbers)
              p_atom_0=p_atoms.copy()
              
              print('  Computing SP energies',file=sys.stdout , flush=True)
              
              #ligand 
              print('     for ligand...',file=sys.stdout , flush=True)  
     
              l_eners=self.run_sp_gas(l_atoms,l_chg)
              if(type(self.calculator_gas)==list):
                  l_gas_energy_0=[]
                  for m in range(len(self.calculator_gas)):
                      l_gas_energy_0.append(l_eners[m]) 
                  l_std_0=np.std(np.array(l_gas_energy_0)) 
              else:                                     
                  l_gas_energy_0=l_eners[0]      

              #protein
              if(protpdb==prev_pdb):
                 print('     using prviously computed for protein...',file=sys.stdout , flush=True) 
                 p_eners=protE
                 
              else:
                 print('     for protein...',file=sys.stdout , flush=True) 
                 p_eners=self.run_sp_gas(p_atoms,p_chg)

              protE=p_eners
              prev_pdb=protpdb
                 
              if(type(self.calculator_gas)==list):
                  p_gas_energy_0=[]
                  for m in range(len(self.calculator_gas)):
                      p_gas_energy_0.append(p_eners[m]) 
                  p_std_0=np.std(np.array(p_gas_energy_0)) 
              else:                                     
                  p_gas_energy_0=p_eners[0] 

              #protein-ligand complex
              print('     for protein-ligand-complex...',file=sys.stdout , flush=True)

              pl_eners=self.run_sp_gas(pl_atoms,pl_chg)
              if(type(self.calculator_gas)==list):
                  pl_gas_energy_0=[]
                  for m in range(len(self.calculator_gas)):
                      pl_gas_energy_0.append(pl_eners[m]) 
                  pl_std_0=np.std(np.array(pl_gas_energy_0)) 
              else:                                     
                  pl_gas_energy_0=pl_eners[0]  
                                                                   
              if(type(self.calculator_gas)==list):
                 binding_e_gas_0=[]

                 for m in range(len(self.calculator_gas)):
                     e0=pl_gas_energy_0[m]-(p_gas_energy_0[m]+l_gas_energy_0[m])
                     binding_e_gas_0.append(e0)

                 bind_std_0=np.std(np.array(binding_e_gas_0))
                
              else:
                 binding_e_gas_0=pl_gas_energy_0-(p_gas_energy_0+l_gas_energy_0)     

        
              #fill out dictionary             
              #number of atoms
              inter_dict[dict_key]["PL_N_atoms"] = len(pl_numbers)
              inter_dict[dict_key]["P_N_atoms"] = len(p_numbers)
              inter_dict[dict_key]["L_N_atoms"] = len(l_numbers)
          
              #energies
              if(type(self.calculator_gas)==list):
                  for m in range(len(self.calculator_gas)):
                  
                      tstr=self.model_names[1]+"_gas_model_"+str(m)
                     
                      inter_dict[dict_key]["PL_"+tstr+'_hartrees'] = pl_gas_energy_0[m] 
                      inter_dict[dict_key]["P_"+tstr+'_hartrees'] = p_gas_energy_0[m] 
                      inter_dict[dict_key]["L_"+tstr+'_hartrees'] = l_gas_energy_0[m]   
                      
                      mkey0='E_interaction_'+tstr+'_hartrees'
                      mkey1='E_interaction_'+tstr+'_kcal'
                      mkey10='STD_PL_'+tstr+'_hartrees'
                      mkey11='STD_P_'+tstr+'_hartrees'
                      mkey12='STD_L_'+tsts+'_hartrees'
                      mkey13='STD_E_interaction'+tstr+'_hartrees'                         
                                         
                      inter_dict[dict_key][mkey0]=binding_e_gas_0[m]                   
                      inter_dict[dict_key][mkey1]=binding_e_gas_0[m]*self.Eh2kcal
                      inter_dict[dict_key][mkey10]=pl_std_0
                      inter_dict[dict_key][mkey11]=p_std_0
                      inter_dict[dict_key][mkey12]=l_std_0
                      inter_dict[dict_key][mkey13]=bind_std_0
             
              else:
     
                  tstr=self.model_names[1]+"_gas"
                     
                  inter_dict[dict_key]["PL_"+tstr+'_hartrees'] = pl_gas_energy_0
                  inter_dict[dict_key]["P_"+tstr+'_hartrees'] = p_gas_energy_0
                  inter_dict[dict_key]["L_"+tstr+'_hartrees'] = l_gas_energy_0  

                  mkey0='E_interaction_'+tstr+'_hartrees'  
                  mkey1='E_interaction_'+tstr+'_kcal'   
                  inter_dict[dict_key][mkey0]=binding_e_gas_0            
                  inter_dict[dict_key][mkey1]=binding_e_gas_0*self.Eh2kcal

  
      return inter_dict,p_gas_energy_0

  def rdkit2ase(self,molecule):
       rdkitcoord=np.empty((0,3),float)
       rdkitelem=[]
       for i, atom in enumerate(molecule.GetAtoms()):
           positions = molecule.GetConformer().GetAtomPosition(i)
           coord = np.array([float(positions.x),float(positions.y),float(positions.z)], dtype=np.float64)
           rdkitcoord=np.vstack([rdkitcoord, coord])
           rdkitelem.append(atom.GetSymbol())
    
       asemol=Atoms(rdkitelem)
       asemol.set_positions(rdkitcoord)
       return asemol
            
  def get_thermo(self,lmolfiles):
      #bound conformer has 0 entropy so we do not need to perform for that
      local_mols=[]
      for inf in lmolfiles:
          suppl=Chem.SDMolSupplier(inf,removeHs=False)
          m=[x for x in suppl] 
          local_mols.extend(m) 

            
      lmol_names=[mol.GetProp('_Name') for mol in local_mols]
      entropy_dict=dict()

      for i,lmol in enumerate(local_mols):

          latoms=self.rdkit2ase(lmol)
          
          lchg=Chem.rdmolops.GetFormalCharge(lmol)

          S_bound=0.0               
               
          if(self.settings.nnp=='aimnet'):
             self.calculator_solv.do_reset()   
             self.calculator_solv.set_charge(float(lchg))  
              
          latoms.set_calculator(self.calculator_solv)
          potentialenergy=latoms.get_potential_energy()  
          try:
             vib = Vibrations(latoms)
             vib.clean()
             vib.run()
             vib_energies = vib.get_energies()
             thermo = IdealGasThermo(vib_energies=vib_energies,
                                     potentialenergy=potentialenergy,
                                     atoms=latoms,
                                     geometry='nonlinear',
                                     symmetrynumber=s1, spin=0)

             S_local = thermo.get_entropy(temperature=298.15, pressure=101325.)*ev2hatree
          except:
             print('      Cannot compute for local conformer',file=sys.stdout , flush=True)
             S_local=0.0

          if(os.path.exists('vib')): shutil.rmtree('vib', ignore_errors=True) 

          entropy_dict[lmol_names[i]]=[S_bound,S_local]
                    
      return entropy_dict           

  def get_strain_dict(self,infile):
    
      
      strain_computer=compute_ligand_strain(self.config,
                                            calculator=self.calculator_solv,
                                            write_header=False)
                                            
      strain_dict,ligdir,self.batch_config=strain_computer.run(infile=infile)

      self.strain_dicts.append(strain_dict) 
      
      ligfiles=[]

      for f in glob.glob1(ligdir,"*.sdf"):
          ligf=ligdir+'/'+f
          ligdir_path=os.path.abspath(os.path.join(ligf, os.pardir))
          ligfiles.append(ligdir_path+'/'+f)    
           
      return ligfiles,strain_dict
                
                   
  def run(self):    


      """
      GET CALCULATORS 
      """   
      
      #FOR CPCM NON NB MODELS
      calc_config=dict()
      calc_config['is_NB']=False          
      calc_config['egas']=True            
      calc_config['isensemble']=self.settings.isensemble
      calc_config['is_qbc']=False 

      self.model_file_names=self.nnp_calculators(calc_config)

      if(self.settings.opt_in_pocket):
        get_models=get_calculator(self.settings.nnp,
                                  sol_model_name='b973c_cpcm',
                                  gas_model_name='b973c',
                                  egas=False,
                                  isensemble=self.settings.isensemble,
                                  model_no=0,
                                  is_qbc=False,
                                  is_NB=True)  

        nb_calculators,nb_model_file_name=get_models.run()
        self.calculator_solv_nb=nb_calculators[0]
        self.nb_model_file_name=nb_model_file_name[0]


         
      print_config=self.get_print_config()   
      print_header(print_config) 
      
         
      self.settings.restrain_config['calculator']=self.calculator_solv
      self.settings.restrain_config['workdir']=self.settings.parentdir
         
      if not os.path.exists(self.settings.savedir): 
          os.mkdir(self.settings.savedir)

      if(self.settings.opt_in_pocket and not os.path.exists(self.settings.pocket_dir)): 
          os.mkdir(self.settings.pocket_dir)

      jf=self.settings.jsonfile.split('/')[-1]
      self.settings.jsonfile=self.settings.savedir+'/'+jf


      #FIRST DO OPTIMIZATION IF REQUESTED
      if (self.settings.opt_in_pocket):
         #pdb_lig_pairs=dict()
         new_ligand_files=[]
         
         for idx,infile in enumerate(self.settings.ligfiles):
             lhead=infile.split('/')[-1].split('.')[0].split("_ligands")[0] #bace
             prot_fname=lhead+"_protein"
             prot_pdb=os.path.join(self.settings.pdbdir, prot_fname+'.pdb')
             print('Optimizing for %15s & %15s \n'%(prot_pdb.split('/')[-1],infile.split('/')[-1]),file=sys.stdout , flush=True)

             self.settings.pocket_min_config['prot_pdb']=prot_pdb
             self.settings.pocket_min_config['ligands_sdf']=infile
             self.settings.pocket_min_config['prot_fname']=prot_fname
             self.settings.pocket_min_config['calculator']=self.calculator_solv_nb
             self.settings.pocket_min_config['extra_charge']=self.settings.add_chg
             self.settings.pocket_min_config['keep_het']=self.settings.keep_het
             
             
             optimizer=opt_PL_complex(pocket_min_config=self.settings.pocket_min_config)
             
             out_pdb_files,out_ligand_files,new_add_chg=optimizer.run()
             self.settings.add_chg=int(float(new_add_chg))
             
             nlp=[os.path.join(self.settings.pocket_dir,l.split('/')[-1]) for l in out_ligand_files]
             new_ligand_files.extend(nlp)

         #update ligand files, pdb and ligand directories
         self.settings.ligfiles=new_ligand_files
         self.settings.pdbdir=self.settings.pocket_dir
         self.settings.ligdir=self.settings.pocket_dir
         print("Performing calculations with ligand conformations obtained with optimizations in pocket\n",file=sys.stdout , flush=True)
         
      else:
         print("Performing calculations with starting ligand conformations\n",file=sys.stdout , flush=True)
        
      pergamonn_binding_dict=dict()   
      
      for idx,infile in enumerate(self.settings.ligfiles):
      
         base_file=infile

         pergamonn_key=infile.split('/')[-1].split('.')[0].split('_')[0] #bace
 
         # INTERACTION ENERGY COMPONENTS
         """
         1. INTERACTION ENERGY COMPONENTS
         """
         print('STEP 1. COMPUTING INTERACTION ENERGY...\n',file=sys.stdout , flush=True)   
         inter_dict,E=self.get_interaction([base_file])
         print('\n',file=sys.stdout , flush=True)
         #print('pergamonn_key',pergamonn_key)
         if(self.settings.only_inter):
            if(pergamonn_key in pergamonn_binding_dict.keys()):
               for key,val in inter_dict.items():
                   #print('key:',key)
                   pergamonn_binding_dict[pergamonn_key][key]=val
            else:
               pergamonn_binding_dict[pergamonn_key]=inter_dict 
                               
         else:
            """
            2. COMPUTE SOLVATION ENERGY
            """
            print('STEP 2. COMPUTE SOLVATION ENERGY...\n',file=sys.stdout , flush=True)
            batch_config = {"batchsize_atoms": self.settings.batchsize_atoms,
                            "optimizing_engine":self.settings.engine.upper()} 
                            
            sol_calculator=batched_instantatenous(base_file,
                                                  self.settings.device,
                                                  config=batch_config,
                                                  model_file=self.model_file_names[0])

            out_mols=sol_calculator.run()
            
            E_mol_cpcm=dict()
            for mol in out_mols: 
               #print('mol.title',mol.title)
               E_mol_cpcm[mol.title]=float(mol.data['E_tot'])

            E_mol_gas=dict()
            E_int_gas=dict()
            other_info_dict=dict()
            for kk,vv in inter_dict.items():
                print('inter_dict',kk,vv,file=sys.stdout)
                
            for key,val in inter_dict.items():
                ekey="L_"+self.model_names[1]+"_gas_hartrees"
                mykey=key.split(pergamonn_key+'_')[-1]
                mk2=mykey.split('_')
                print('key',key,file=sys.stdout)
                print('ekey',ekey,file=sys.stdout)
                print('pergamonn_key',pergamonn_key,file=sys.stdout)
                print('mykey',mykey,file=sys.stdout)
                print('mk2',mk2,file=sys.stdout)
                if(len(mk2)>1):
                   if(mk2[-1]==mk2[-2]):
                      mk3=mk2[:-1]
                      mykey='_'.join(mk3)
                #print('gas key',key,mykey)
                E_mol_gas[mykey]=float(inter_dict[key][ekey])

                ekey2='E_interaction_'+self.model_names[1]+'_gas_hartrees'
                E_int_gas[mykey]=float(inter_dict[key][ekey2])
                
                info_dict=dict()
                info_dict["protein_charge"]=inter_dict[key]["protein_charge"]
                info_dict["ligand_charge"]=inter_dict[key]["ligand_charge"]
                info_dict["PL_N_atoms"]=inter_dict[key]["PL_N_atoms"]
                info_dict["P_N_atoms"]=inter_dict[key]["P_N_atoms"]
                info_dict["L_N_atoms"]=inter_dict[key]["L_N_atoms"]
                key2='PL_'+self.model_names[1]+'_gas_hartrees'
                info_dict["E_complex"]=inter_dict[key][key2]
                key2='P_'+self.model_names[1]+'_gas_hartrees'
                info_dict["E_protein"]=inter_dict[key][key2]
                                
                other_info_dict[mykey]=info_dict
             
             
            Esolvation=dict()
            for k,v in E_mol_gas.items():
                Esolvation[k]=E_mol_gas[k]-E_mol_cpcm[k]       

            #IF WE PERFORM STRAIN ENERGY CALCULATIONS WE ALREADY PERFORM
            #RESTRAINED MINIMIZATION SO WE DO NOT NEED THIS PART
            """
            3. COMPUTE RESTRAINED MIN
            
            """
            if(self.settings.inter_from_restrain):
               print('STEP 3. PERFORMIN MINIMIZATION WITH ROTATIONAL CONSTRAINS',file=sys.stdout , flush=True)
               print('        IN AQUEOUS ENVIRONMENT...\n',file=sys.stdout , flush=True)
            
               print('   Input file: %-s'%(base_file.split('/')[-1]),file=sys.stdout , flush=True) 
               if(not os.path.exists(self.settings.restrain_config['bound_dir'])): 
                    os.mkdir(self.settings.restrain_config['bound_dir']) 
             
             
               self.settings.restrain_config['in_sdf']=base_file   
               new_ligfile,bound_dict,no_error=self.bound_computer()
            
               Erestrained_sol=dict()
               for k,v in bound_dict.items():
                   Erestrained_sol[k]=float(bound_dict[k]['bound_energy_hartree'])
 
               print('\n',file=sys.stdout , flush=True)  

               if(self.settings.inter_from_restrain):
                   print('  Step 3.1. Computing Interaction & Solvation Energy From Restrained Minimization...\n',file=sys.stdout , flush=True)   
                   inter_dict_r,E=self.get_interaction([new_ligfile])

                   E_r_mol_gas=dict()
                   E_r_int_gas=dict()

                   for key,val in inter_dict_r.items():
                      ekey="L_"+self.model_names[1]+"_gas_hartrees"
                      mykey=key.split(pergamonn_key+'_')[-1]
                      mk2=mykey.split('_')
                      if(mk2[-1]==mk2[-2]):
                         mk3=mk2[:-1]
                         mykey='_'.join(mk3)
                   
                      E_r_mol_gas[mykey]=float(inter_dict_r[key][ekey])

                      ekey2='E_interaction_'+self.model_names[1]+'_gas_hartrees'
                      E_r_int_gas[mykey]=float(inter_dict_r[key][ekey2])
               
                   Esolvation_r=dict()
                   for k,v in E_r_mol_gas.items():
                       Esolvation_r[k]=E_r_mol_gas[k]-Erestrained_sol[k] 
                   print('\n',file=sys.stdout , flush=True)
                
                                                          
            """
            4. PERFORM LOCAL MINIMIZATION FOR FILES UPDATED AT STEP 1
            """
            if(self.settings.inter_from_restrain):
               print('STEP 4. PERFORMING LOCAL MINIMIZATION IN AQUEOUS ENVIRONMENT',file=sys.stdout , flush=True)
               print('        FOR STARTING CONFORMATIONS OF LIGANDS...\n',file=sys.stdout , flush=True)
            else:
               print('STEP 3. PERFORMING LOCAL MINIMIZATION IN AQUEOUS ENVIRONMENT',file=sys.stdout , flush=True)
               print('        FOR STARTING CONFORMATIONS OF LIGANDS...\n',file=sys.stdout , flush=True)
                   
            #self.batch_config['local_dir']=self.batch_config['work_dir']+'/min_local'
            if(not os.path.exists(self.settings.batch_config['local_dir'])): 
                 os.mkdir(self.settings.batch_config['local_dir']) 
            self.settings.batch_config['in_sdf']=base_file  
            local_ligfiles,local_dict=self.local_computer(base_file)

            Elocal_sol=dict()
            E_pose_conf_local=dict()
            if(self.settings.inter_from_restrain):
               E_restrain_conf_local=dict()
               
            for k,val in local_dict.items(): 
                
                Elocal_sol[k]=float(local_dict[k]['local_energy_hartree'])
                E_pose_conf_local[k]=E_mol_cpcm[k]-Elocal_sol[k]
                if(self.settings.inter_from_restrain):
                   if(k in Erestrained_sol.keys()):
                      E_restrain_conf_local[k]=Erestrained_sol[k]-Elocal_sol[k]
                   else:
                      E_restrain_conf_local[k]=np.nan
                   
            print('\n',file=sys.stdout , flush=True)
             
            """
            5. COMPUTE ENTROPY CHANGE
            """
           
            #print('STEP 4. COMPUTING CHANGE OF ENTROPY', file=sys.stdout , flush=True)
            #print('        FOR LIGANDS IN AQUEOUS ENVIRONMENT...\n', file=sys.stdout , flush=True)         
            #entropy_dict=self.get_thermo([local_ligfiles])
            #print('\n', file=sys.stdout , flush=True)
            
            
            """
            CREATE DICTIONARIES
            """

            moldict=dict()
            for k,v in E_mol_gas.items():
                cdict=dict()
                
                cdict['E_gas']=E_mol_gas[k]
                cdict['E_cpcm']=E_mol_cpcm[k]
                if(self.settings.inter_from_restrain):
                   if(k in Erestrained_sol.keys()):
                      cdict['E_restrained_min_cpcm']=Erestrained_sol[k]
                   else:
                      cdict['E_restrained_min_cpcm']=np.nan
                                      
                cdict['E_local_min_cpcm']=Elocal_sol[k]
                
                cdict['E_interaction']=E_int_gas[k]
                cdict['E_solvation']=Esolvation[k]
                
                if(self.settings.inter_from_restrain):
                   if(k in Erestrained_sol.keys()):
                      cdict['E_restrained_min_gas']=E_r_mol_gas[k]
                      cdict['E_interaction_from_restrained']=E_r_int_gas[k]
                      cdict['E_solvation_from_restrained']=Esolvation_r[k]  
                   else:
                      cdict['E_restrained_min_gas']=np.nan
                      cdict['E_interaction_from_restrained']=np.nan
                      cdict['E_solvation_from_restrained']=np.nan 
                      
                """
                if (self.settings.opt_in_pocket): 
                   key='E_conformation_from_pocket_opt'
                else:
                   key='E_conformation_from_pose' 
                """                     
                cdict['E_conformation_from_pose']=E_pose_conf_local[k]  
                if(self.settings.inter_from_restrain):               
                   cdict['E_conformation_from_restrained']=E_restrain_conf_local[k]

                cdict['E_interaction_kcal']=E_int_gas[k]*self.Eh2kcal
                cdict['E_solvation_kcal']=Esolvation[k]*self.Eh2kcal
                
                if(self.settings.inter_from_restrain):
                   if(k in Erestrained_sol.keys()):
                      cdict['E_interaction_from_restrained_kcal']=E_r_int_gas[k]*self.Eh2kcal
                      cdict['E_solvation_from_restrained_kcal']=Esolvation_r[k]*self.Eh2kcal
                   else:
                      cdict['E_interaction_from_restrained_kcal']=np.nan
                      cdict['E_solvation_from_restrained_kcal']=np.nan
                   
                                                   
                cdict['E_conformation_from_pose_kcal']=E_pose_conf_local[k]*self.Eh2kcal
                if(self.settings.inter_from_restrain):
                   if(k in Erestrained_sol.keys()):
                      cdict['E_conformation_from_restrained_kcal']=E_restrain_conf_local[k]*self.Eh2kcal
                   else:
                      cdict['E_conformation_from_restrained_kcal']=np.nan
                                   
                cdict['E_entropy_change']=np.nan
                cdict['E_entropy_change_kcal']=np.nan
                
                info_dict=other_info_dict[k]
                for k2,v2 in info_dict.items():
                    cdict[k2]=v2
                    
                moldict[k]=cdict
                if(pergamonn_key in pergamonn_binding_dict.keys()):
                   pergamonn_binding_dict[pergamonn_key][k]=cdict
                else:
                   pergamonn_binding_dict[pergamonn_key]=moldict   
                               

            #prd=json.dumps(pergamonn_binding_dict,indent=2) 
            #print(prd)             
         print("%s\n"%('-'*90),file=sys.stdout , flush=True)
         
         
      #prd=json.dumps(pergamonn_binding_dict,indent=2)
      #print(prd)
       
 
      #write jsonfile
      #self.settings.jsonfile
      try:
        to_unicode = unicode
      except NameError:
        to_unicode = str    
                     
      if not os.path.isfile(self.settings.jsonfile):
        jsondict=pergamonn_binding_dict
      else:     
        with open(self.settings.jsonfile) as injson:
            jsondict = json.load(injson)
            jsondict.update(pergamonn_binding_dict)
      
      with io.open(self.settings.jsonfile, 'w', encoding='utf8') as outfile:
        str_ = json.dumps(jsondict,
                          indent=4, 
                          sort_keys=False,
                          separators=(',', ': '), 
                          ensure_ascii=False)
                          
        outfile.write(to_unicode(str_))
            


    
      
