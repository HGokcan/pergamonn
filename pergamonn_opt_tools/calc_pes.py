import os
import sys
import glob
import io
import yaml
import json
import torch
import psutil
import numpy as np
import shutil
import copy

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdMolTransforms
from rdkit.Chem import rdForceFieldHelpers


from openbabel import pybel


from pergamonn_opt_tools.optimization_settings import optimization_settings
from pergamonn_opt_tools.get_calculators_and_names import get_calculators 
from pergamonn_opt_tools.restrained_min_performer import perform_restrained_minimization

from pergamonn import pergamonn_header

def print_header(config_dict):
    #Calvin S https://patorjk.com/software/taag/#p=display&f=Graffiti&t=Type%20Something%20
    print("""
┌─┐┌─┐┌─┐  ┌─┐┌─┐┌─┐┌┐┌
├─┘├┤ └─┐  └─┐│  ├─┤│││
┴  └─┘└─┘  └─┘└─┘┴ ┴┘└┘
    """, file=sys.stdout , flush=True) 
    print('---------------------------------------------------------------------------------', file=sys.stdout , flush=True)    
    print("\n\n", file=sys.stdout , flush=True)
    for key,val in config_dict.items():
        print('%-30s : %-50s'%(str(key),str(val)), file=sys.stdout , flush=True)
    print('\n', file=sys.stdout , flush=True)    
    print('---------------------------------------------------------------------------------', file=sys.stdout , flush=True)    
    print("\n\n", file=sys.stdout , flush=True)
    
        
class calc_pes:

  def __init__(self,config=None,logfile=None):
                   
      self.config=config
      self.settings=None
      self.logfile=logfile
      
      self.model_name=None
      self.model_file_name=None
      self.calculator_solv=None
      self.calculator_gas=None
      
      self.qbc_calculators=None
      self.qbc_model_file_names=None
      self.qbc_model_names=None
      
      self.h2kcal=627.51

  def write_header(self):
  
      print_config=dict()
      
      print_config['input directory']=self.settings.inpdir.split('/')[-1]     
      print_config['input files']=[f.split('/')[-1] for f in self.settings.inpfiles] 
      if(not self.settings.egas):
         print_config['in vacuo']=self.settings.esol
      else:   
         print_config['in vacuo']=self.settings.egas 
          
      print_config['model']=self.model_file_name.split('.')[0]   
      
      print_config['fmax']=self.settings.fmax 
      
      if(not self.settings.restrain): 
         print_config['frms']=self.settings.frms   
         print_config['optimization']='local, full'   
      else:
         
         if(self.settings.restrain_dih is not None):
            print_config['optimization']='restrain on selected torsions'
            print_config['torsions']=self.settings.restrain_dih
         elif(self.settings.restrain_ang is not None):
            print_config['optimization']='restrain on  selected angles'
            print_config['angles']=self.settings.restrain_ang
         elif(self.settings.restrain_bond is not None):
            print_config['optimization']='restrain on  selected bonds'
            print_config['bonds']=self.settings.restrain_bond
         else:
            print_config['optimization']='restrain on torsions (full)'               
                                
      print_config['ensemble']=self.settings.isensemble
      if(self.settings.do_qbc):
         print_config['do qbc']=self.settings.do_qbc

      print_config['output directory']=self.settings.savedir.split('/')[-1]
      print_config['output json']=self.settings.jsonfile.split('/')[-1]
      
      print_header(print_config) 

  def get_models(self):
      _oc,_on,_ofn=get_calculators(self.settings.model,
                                   self.settings.egas,self.settings.esol,
                                   self.settings.gas_model_name,
                                   self.settings.sol_model_name,
                                   self.settings.isensemble,
                                   self.settings.model_no,
                                   self.settings.do_qbc,
                                   is_NB=False,
                                   single_model=self.settings.single_model)
                       
      self.calculator_solv=_oc[0]
      self.calculator_gas=_oc[1]
      self.qbc_calculators=_oc[2]
      self.model_names=_on[0]
      self.qbc_model_names=_on[1]
      self.model_file_name=_ofn[0]
      self.qbc_model_file_names=_ofn[1]   
      
      
  def generate_conformers(self,rdkitmol):      
  
      confs = []
      filenames = []
      step=self.settings.scan_step
      max_val= self.settings.scan_max_val
      min_val= self.settings.scan_min_val
      out_mols=[]
      
      if(self.settings.restrain_dih is not None):
         mylen=len(self.settings.restrain_dih)
         max_val=int(max_val)
         min_val=int(min_val)
         if(mylen==1): 
             tor=self.settings.restrain_dih[0]
         elif(mylen==2):
             tor1=self.settings.restrain_dih[0]
             tor2=self.settings.restrain_dih[1]
                         
      elif(self.settings.restrain_ang is not None):
         mylen=len(self.settings.restrain_ang)
         max_val=int(max_val)
         min_val=int(min_val)
         if(mylen==1): 
             tor=self.settings.restrain_ang[0]
         elif(mylen==2):
             tor1=self.settings.restrain_ang[0]
             tor2=self.settings.restrain_ang[1]
                      
      elif(self.settings.restrain_bond is not None):
         mylen=len(self.settings.restrain_bond)
         max_val=float(max_val)
         min_val=float(min_val)  
         if(mylen==1): 
             tor=self.settings.restrain_bond[0]
         elif(mylen==2):
             tor1=self.settings.restrain_bond[0]
             tor2=self.settings.restrain_bond[1]
               
      if(mylen==1):
          
          a0=int(tor[0])
          a1=int(tor[1])

          if(self.settings.restrain_dih is not None or 
             self.settings.restrain_ang is not None):             
             a2=int(tor[2])
    
          if(self.settings.restrain_dih is not None):   
             a3=int(tor[3])

          if(self.settings.restrain_bond is not None):       
             _dlist=np.arange(min_val, (max_val+step),step)
             degrees_list=[d for d in _dlist if d<(max_val+step)]
             if(max_val not in degrees_list): degrees_list.append(max_val)
             
          else:   degrees_list=range(min_val, (max_val+step),step)
          
          #for deg in range(min_val, (max_val+step), step):
          for deg in degrees_list:
              
              if(self.settings.restrain_dih is not None):
                 rdMolTransforms.SetDihedralDeg(rdkitmol.GetConformer(0),a0,a1,a2,a3,deg)              
                 mp = rdForceFieldHelpers.MMFFGetMoleculeProperties(rdkitmol)
                 ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(rdkitmol, mp)
                 ff.MMFFAddTorsionConstraint(a0, a1, a2, a3, False, deg, deg, 1000.0,)

              elif(self.settings.restrain_ang is not None):
                 rdMolTransforms.SetAngleDeg(rdkitmol.GetConformer(0),a0,a1,a2,deg)              
                 mp = rdForceFieldHelpers.MMFFGetMoleculeProperties(rdkitmol)
                 ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(rdkitmol, mp)
                 ff.MMFFAddAngleConstraint(a0, a1, a2, False, deg, deg, 1000.0,)
                 
              elif(self.settings.restrain_bond is not None):
                 rdMolTransforms.SetBondLength(rdkitmol.GetConformer(0),a0,a1,deg)              
                 mp = rdForceFieldHelpers.MMFFGetMoleculeProperties(rdkitmol)
                 ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(rdkitmol, mp)
                 ff.MMFFAddDistanceConstraint(a0, a1, False, deg, deg, 1000.0,)

                 
              AllChem.OptimizeMolecule(ff, maxIters=200)
              ff.Minimize(maxIts=1000)

       
              #conf = Chem.Mol(rdkitmol,confId=0)
              #out_mol=(deg,conf)  
              
              #from parametrize
              new_mol = copy.deepcopy(rdkitmol)
              out_mol=(deg,new_mol)

              out_mols.append(out_mol)  
              
          
      elif(mylen==2):

          a0=int(tor1[0])
          a1=int(tor1[1])
          b0=int(tor2[0])
          b1=int(tor2[1])
         
          if(self.settings.restrain_dih is not None or 
             self.settings.restrain_ang is not None):
             a2=int(tor1[2])
             b2=int(tor2[2])

          if(self.settings.restrain_dih is not None):   
             a3=int(tor1[3])
             b3=int(tor2[3])

            
          if(self.settings.restrain_bond is not None):       
             #print(min_val,max_val,step)
             _dlist=np.arange(min_val, (max_val+step),step)
             degrees_list=[d for d in _dlist if d<(max_val+step)]
             if(max_val not in degrees_list): degrees_list.append(max_val)
             
          else:   degrees_list=range(min_val, (max_val+step),step)
          
          #print('degrees_list',degrees_list)
          
          #for i in range(min_val, (max_val+step), step):
          for i in degrees_list:
              for deg1, deg2 in zip(np.repeat(i, len(degrees_list)), degrees_list):
            
                  if(self.settings.restrain_dih is not None):
                    rdMolTransforms.SetDihedralDeg(rdkitmol.GetConformer(0), a0, a1, a2, a3, i)
                    rdMolTransforms.SetDihedralDeg(rdkitmol.GetConformer(0), b0, b1, b2, b3, deg2)
                    mp = rdForceFieldHelpers.MMFFGetMoleculeProperties(rdkitmol)
                    ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(rdkitmol, mp)
                    ff.MMFFAddTorsionConstraint(a0, a1, a2, a3, False, i, i, 1000.0,)
                    ff.MMFFAddTorsionConstraint(b0, b1, b2, b3, False, deg2, deg2, 1000.0,)

                  elif(self.settings.restrain_ang is not None):
                    rdMolTransforms.SetAngleDeg(rdkitmol.GetConformer(0),a0,a1,a2,i)  
                    rdMolTransforms.SetAngleDeg(rdkitmol.GetConformer(0),b0,b1,b2,deg2)                             
                    mp = rdForceFieldHelpers.MMFFGetMoleculeProperties(rdkitmol)
                    ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(rdkitmol, mp)
                    ff.MMFFAddAngleConstraint(a0, a1, a2, False, i, i, 1000.0,)
                    ff.MMFFAddAngleConstraint(b0, b1, b2, False, deg2, deg2, 1000.0,)
                    
                  elif(self.settings.restrain_bond is not None):
                    rdMolTransforms.SetBondLength(rdkitmol.GetConformer(0),a0,a1,i) 
                    rdMolTransforms.SetBondLength(rdkitmol.GetConformer(0),b0,b1,deg2)               
                    mp = rdForceFieldHelpers.MMFFGetMoleculeProperties(rdkitmol)
                    ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(rdkitmol, mp)
                    ff.MMFFAddDistanceConstraint(a0, a1, False, i, i, 1000.0,) 
                    ff.MMFFAddDistanceConstraint(a0, a1, False, deg2, deg2, 1000.0,)               

                  
                  AllChem.OptimizeMolecule(ff, maxIters=200)
                  ff.Minimize(maxIts=1000)  
                  conf = Chem.Mol(rdkitmol,confId=0)
                  out_mol=(i,deg2,conf)        
                  out_mols.append(out_mol)           

      return out_mols

  def rearrange_dict(self,result_dict,mol_names):

      if(self.settings.restrain_dih is not None):
         restrain_keys=['constrained_dih','constrained_dih_values']
         strip_txt='dihedral_'
      elif(self.settings.restrain_ang is not None):
         restrain_keys=['constrained_ang','constrained_ang_values']
         strip_txt='angle_'
      elif(self.settings.restrain_bond is not None):
         restrain_keys=['constrained_bond','constrained_bond_values']
         strip_txt='bond_'
      else:   
         restrain_keys=['constrained_dih','constrained_dih_values'] 
         strip_txt='dihedral_'

      out_dict=dict()

      for fname,val in result_dict.items():
          
          mol_dict=dict()
          for mname,val2 in val.items():
              #print(mname)
              ekey='E_hartrees_'+mname.strip(strip_txt)
              ckey='Converged_'+mname.strip(strip_txt)

              key1='bound_energy_hartree'
              key2='bound_final_fmax_eV/A'
              key3=restrain_keys[0]

              ener=val2[key1]
              converged=val2[key2]<=self.settings.fmax
              fixed_indices=val2[key3]
              
              if(ekey not in mol_dict.keys()):
                 mol_dict[ekey]=float(ener)
              if(ckey not in mol_dict.keys()):
                 mol_dict[ckey]=converged
                                  
              if(key3 not in mol_dict.keys()):
                 mol_dict[key3]=fixed_indices              

           
          val_dict=dict() 
          for key,val in mol_dict.items():
              if('Converged' not in key and 
                 restrain_keys[0] not in key):
                  val_dict[key]=val
                  
          for key,val in mol_dict.items():
              if(restrain_keys[0] in key):
                  val_dict[key]=val
                                          
          for key,val in mol_dict.items():
              if('Converged' in key):
                  val_dict[key]=val

          out_dict[fname]=val_dict
          
      return  out_dict 
      
            
   
  def run(self):
  
      if(self.config is None):
         print('Error: there is no settings file is provided with --config', file=sys.stdout , flush=True)
         sys.exit(-1)

      self.settings=optimization_settings() 
      self.settings.read_config(self.config)
      
      if(self.settings.logger_f is not None):
         old_stdout = sys.stdout
         log_file = open(self.settings.logger_f,"w")
         sys.stdout = log_file
      
      pergamonn_header()
      self.get_models()      
      
      self.write_header()

      if not os.path.exists(self.settings.savedir): 
          os.mkdir(self.settings.savedir)      

      if(not self.settings.do_qbc or 
         self.settings.isensemble or 
         self.settings.single_model):
             
         if(self.settings.esol):
            self.settings.restrain_config['calculator']=self.calculator_solv
         else:
            self.settings.restrain_config['calculator']=self.calculator_gas  
 
 
      if(self.settings.restrain_dih is not None):
         key_head='dihedral_'
         midn='d'
      elif(self.settings.restrain_ang is not None):
         key_head='angle_'
         midn='a'
      elif(self.settings.restrain_bond is not None):
         key_head='bond_'
         midn='b'
      else:   
         key_head='dihedral_'
         midn='d'
         
       
      mol_names=[] 
      result_dict=dict()         
      for file in self.settings.inpfiles:
          suppl=Chem.SDMolSupplier(file,removeHs=False)
          rdkitmols = [x for x in suppl if x is not None]
          
          mykey=file.split('/')[-1].split('.')[0]


          out_dict=dict()
                    
          for rdkitmol in rdkitmols:
            '''
            #if 1D conformers[0]=(deg,mol)
            #if 2D conformers[0]=(deg1,deg2,mol)
            '''
            molname=rdkitmol.GetProp('_Name')
            
            #From parametrize
            #optimize molecule with FF first
            mp = rdForceFieldHelpers.MMFFGetMoleculeProperties(rdkitmol)
            ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(rdkitmol, mp)
            AllChem.OptimizeMolecule(ff, maxIters=200)
            ff.Minimize()
                      
            conformers=self.generate_conformers(rdkitmol) #[]
            for i,tor_mol_pair in enumerate(conformers):
              
              if(len(tor_mol_pair)==2):

                 if(self.settings.restrain_bond is not None):
                     tp1="{:.2f}".format(tor_mol_pair[0]) #str(tor_mol_pair[0])#.replace('.','p')
                 else:
                     tp1=str(tor_mol_pair[0])
                                      
                 out_name=molname+'_'+midn+'1_'+tp1 #str(tor_mol_pair[0]) 
                 self.settings.restrain_config['input_mol']=tor_mol_pair[1]
                 
                 tor_mol_pair[1].SetProp('_Name',out_name)
                 
                 out_dict_key=key_head+tp1#str(tor_mol_pair[0])
                 
              elif(len(tor_mol_pair)==3):
                 if(self.settings.restrain_bond is not None):
                     tp1="{:.2f}".format(tor_mol_pair[0]) #str(tor_mol_pair[0])#.replace('.','p')
                     tp2="{:.2f}".format(tor_mol_pair[1])#str(tor_mol_pair[1])#.replace('.','p')
                 else:
                     tp1=str(tor_mol_pair[0])
                     tp2=str(tor_mol_pair[1])                    
                     
                 out_name=molname+'_'+midn+'1_'+tp1+'_'+midn+'2_'+tp2 
                 self.settings.restrain_config['input_mol']=tor_mol_pair[2]   
                 out_mol_name=out_name
                 tor_mol_pair[2].SetProp('_Name',out_mol_name)
  
                 #out_dict_key=key_head+str(tor_mol_pair[0])+'_'+str(tor_mol_pair[1])
                 out_dict_key=key_head+tp1+'_'+tp2
                 
              mnames=(mykey,[out_dict_key])
              mol_names.append(mnames)
                           
              file_head=self.settings.restrain_config['bound_dir']+"/"
              file_tail='_restrained_min.sdf'
              fout=file_head+out_name+file_tail 
              self.settings.restrain_config['outsdf']=fout
              
              min_performer=perform_restrained_minimization(in_config=self.settings.restrain_config)
              min_dict,minmols,invalid_molnames=min_performer.run() 
              if(len(minmols)!=0):
                 minkey=out_name                 
                 minvals=min_dict[minkey]
                 out_dict[out_dict_key]=minvals
               
               
          result_dict[mykey]=out_dict
                       
      #RE-ARRANGE TO HAVE PRETTY DICTIONARY  
      out_dict=self.rearrange_dict(result_dict,mol_names)       
      #pr=json.dumps(out_dict,indent=2)
      #print(pr)      
                   
      try:
        to_unicode = unicode
      except NameError:
        to_unicode = str    
                     
      if not os.path.isfile(self.settings.jsonfile):
        jsondict=out_dict
      else:     
        with open(self.settings.jsonfile) as injson:
            jsondict = json.load(injson)
            jsondict.update(out_dict)
      
      with io.open(self.settings.jsonfile, 'w', encoding='utf8') as outfile:
        str_ = json.dumps(jsondict,
                          indent=4, 
                          sort_keys=False,
                          separators=(',', ': '), 
                          ensure_ascii=False)
                          
        outfile.write(to_unicode(str_))
        

      if(self.settings.logger_f is not None):
         sys.stdout = old_stdout
         log_file.close() 
      
         if os.path.exists(self.settings.logger_f):
            srcf=self.settings.logger_f
            dest=self.settings.savedir+"/"+srcf.split('/')[-1]
            shutil.move(srcf, dest) 
           
         
         
         
         
      