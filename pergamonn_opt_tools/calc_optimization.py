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

from openbabel import pybel


from aimnet_models.get_calculators import get_calculator
from pergamonn_opt_tools.local_min_batched import local_min_finder
from pergamonn_opt_tools.restrained_min_performer import perform_restrained_minimization
from pergamonn_opt_tools.optimization_settings import optimization_settings
from pergamonn_opt_tools.get_calculators_and_names import get_calculators 
  
from pergamonn import pergamonn_header

def print_header(config_dict):
    #Calvin S https://patorjk.com/software/taag/#p=display&f=Graffiti&t=Type%20Something%20
    print("""
┌─┐┌─┐┌┬┐┬┌┬┐┬┌─┐┌─┐┌┬┐┬┌─┐┌┐┌
│ │├─┘ │ │││││┌─┘├─┤ │ ││ ││││
└─┘┴   ┴ ┴┴ ┴┴└─┘┴ ┴ ┴ ┴└─┘┘└┘
    """, file=sys.stdout , flush=True) 
    print('---------------------------------------------------------------------------------', file=sys.stdout , flush=True)    
    print("\n\n", file=sys.stdout , flush=True)
    for key,val in config_dict.items():
        print('%-30s : %-50s'%(str(key),str(val)), file=sys.stdout , flush=True)
    print('\n', file=sys.stdout , flush=True)    
    print('---------------------------------------------------------------------------------', file=sys.stdout , flush=True)    
    print("\n\n", file=sys.stdout , flush=True)
    
                                                   
class calc_optimization:

  def __init__(self,config=None,logfile=None,settings=None, wrtheader=True):
                   
      self.config=config
      self.settings=settings
      self.logfile=logfile
      
      
      if(self.settings is not None): self.wrtheader=False
      else: self.wrtheader=wrtheader
      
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
         print_config['in vacuo']=self.settings.egas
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
  
  '''        
  def get_calculators(self):
  
      if(self.settings.egas): 
         self.model_names=[self.settings.gas_model_name]
      else: 
         self.model_names=[self.settings.sol_model_name]
           
      get_models=get_calculator(self.settings.model,
                                sol_model_name=self.settings.sol_model_name,
                                gas_model_name=self.settings.gas_model_name,
                                esol=self.settings.esol,
                                egas=self.settings.egas,
                                isensemble=self.settings.isensemble,
                                model_no=self.settings.model_no,
                                is_qbc=self.settings.do_qbc,
                                is_NB=False)  
                                   

      calculators,model_file_names=get_models.run()

      if(self.settings.esol):
         self.calculator_solv=calculators[0]
         self.model_file_name=model_file_names[0]
                
      else:  
         self.calculator_gas=calculators[0]
         self.model_file_name=model_file_names[0]
         
         if(self.settings.single_model):
            headstr=self.model_names[0]
            m=model_file_names[0]
            new_model_name=headstr+'_'+m.split('.')[0].split('_')[-1]
            self.model_names[0]=new_model_name
            
         if(self.settings.do_qbc):
   
            self.qbc_model_file_names=model_file_names[1:] 
            self.qbc_calculators=calculators[1:]
             
            qbc_models=model_file_names[-4:]
            headstr=self.model_names[0]
            new_mnames=[headstr+'_'+m.split('.')[0].split('_')[-1] for m in qbc_models]
            self.qbc_model_names=new_mnames

  '''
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
          
  def restrained_computer(self,model_file_name):
  
      """
      # PERFORM RESTRAINED MINIMIZATION 
      #    we will loop over molecules and perform restrained minimization
      #    this is mainly because we do not yet have a batch optimizer
      #    that can apply torsional constrains
      """   
          
      qbc_tails=['0','1','2','3']
      if(model_file_name.split('.')[0].split('_')[-1] in qbc_tails):
         fout_tail='_'+model_file_name.split('.')[0].split('_')[-1]
      else:
         fout_tail=''

      file_head=self.settings.restrain_config['bound_dir']+"/"
      file_tail='_restrained_min'+fout_tail+'.sdf'
      fname=self.settings.restrain_config['in_sdf'].split('/')[-1].split('.')[0]
      fout=file_head+fname+file_tail 
      self.settings.restrain_config['outsdf']=fout
                    
      restrain_min=perform_restrained_minimization(in_config=self.settings.restrain_config)
      min_dict,minmols,invalid_molnames=restrain_min.run() 

      min_files=fout
      return min_files,min_dict
        
  def perform_restrained_opt(self):
  
      min_files=[]
      mol_names=[]
      result_dict=dict()
      for file in self.settings.inpfiles:
          mykey=file.split('/')[-1].split('.')[0]
          out_dict=dict()
          
          self.settings.restrain_config['in_sdf']=file
          
          
          mols = list(pybel.readfile(file.split('/')[-1].split('.')[-1],file))
          mnames=(mykey,[mol.title for mol in mols if mol.title not in mol_names])
          mol_names.append(mnames)
                
          if(not self.settings.do_qbc or 
             self.settings.isensemble or 
             self.settings.single_model):
             
             if(self.settings.esol):
                self.settings.restrain_config['calculator']=self.calculator_solv
             else:
                self.settings.restrain_config['calculator']=self.calculator_gas  
             
             minfiles,min_dict=self.restrained_computer(self.model_file_name)
             min_files.append(minfiles)

             if(self.settings.isensemble):
                 out_dict['ensemble']=min_dict 
             else:
                 out_dict[self.model_names[0]]=min_dict 
                            
          if(self.settings.do_qbc):

             for midx,modelf in enumerate(self.qbc_model_file_names):
                self.settings.restrain_config['calculator']=self.qbc_calculators[midx]
                
                minfiles,min_dict=self.restrained_computer(modelf)  
                min_files.append(minfiles)
                key=self.qbc_model_names[midx]
                out_dict[key]=min_dict
            
          result_dict[mykey]=out_dict   
 
      #RE-ARRANGE TO HAVE PRETTY DICTIONARY  
      out_dict=self.rearrange_dict(result_dict,mol_names)   
         
      return out_dict,min_files        
        
  def local_computer(self,infile,model_file_name):

      """
      # FIND LOCAL MINIMA WITH BATCH OPTIMIZER
      """    
      qbc_tails=['0','1','2','3']
      if(model_file_name.split('.')[0].split('_')[-1] in qbc_tails):
         fout_tail=model_file_name.split('.')[0].split('_')[-1]
      else:
         fout_tail=None

      local_finder=local_min_finder(infile,
                                    in_config=self.settings.batch_config,
                                    model_file=model_file_name,
                                    pad_tensors=True,
                                    file_tail=fout_tail)
      min_dict=local_finder.run()

      mindir=self.settings.batch_config['local_dir']
      
      file_tail='_local_min.sdf'

      f=infile.split('/')[-1].split('.')[0]+file_tail
        
      molf=mindir+'/'+f
      mindir_path=os.path.abspath(os.path.join(molf, os.pardir))
      molfiles=mindir_path+'/'+f
      
      return molfiles,min_dict

  def perform_local_opt(self):
  
      min_files=[]
      mol_names=[]
      result_dict=dict()
      for file in self.settings.inpfiles:
          mykey=file.split('/')[-1].split('.')[0]
          out_dict=dict()
          
          mols = list(pybel.readfile(file.split('/')[-1].split('.')[-1],file))
          mnames=(mykey,[mol.title for mol in mols if mol.title not in mol_names])
          mol_names.append(mnames)
                
          if(not self.settings.do_qbc or 
             self.settings.isensemble or 
             self.settings.single_model):
             
             minfiles,min_dict=self.local_computer(file,self.model_file_name)
             min_files.append(minfiles)

             if(self.settings.isensemble):
                 out_dict['ensemble']=min_dict 
             else:
                 out_dict[self.model_names[0]]=min_dict 
                            
          if(self.settings.do_qbc):
             
             for midx,modelf in enumerate(self.qbc_model_file_names):
                minfiles,min_dict=self.local_computer(file,modelf)  
                min_files.append(minfiles)
                key=self.qbc_model_names[midx]
                out_dict[key]=min_dict
            
          result_dict[mykey]=out_dict   
          
      #RE-ARRANGE TO HAVE PRETTY DICTIONARY     
      out_dict=self.rearrange_dict(result_dict,mol_names)
         
      return out_dict,min_files

  def rearrange_dict(self,result_dict,mol_names):

      if(self.settings.restrain_dih is not None):
         restrain_keys=['constrained_dih','constrained_dih_values']
      elif(self.settings.restrain_ang is not None):
         restrain_keys=['constrained_ang','constrained_ang_values']
      elif(self.settings.restrain_bond is not None):
         restrain_keys=['constrained_bond','constrained_bond_values']
      else:   
         restrain_keys=['constrained_dih','constrained_dih_values'] 

      out_dict=dict()
      
      for fname,val in result_dict.items():
          for f in mol_names: 
             if f[0]==fname: my_mol_names=f[1]

          fdict=dict()
          
          eners=[]
          conv=[]
          fixed_indices=[]
          fixed_vals=[]
          
          for mname,val2 in val.items():
              ekey='E_'+mname+'_hartrees'
              ckey='Converged_'+mname
              
              if(not self.settings.restrain):
                 key1='local_energy_hartree'
                 key2='local_final_fmax_eV/A'
                            
              else:
                 dkey=restrain_keys[0] #'constrained_dih'
                 dkeyv=restrain_keys[1] #'constrained_dih_values'
                 key1='bound_energy_hartree'
                 key2='bound_final_fmax_eV/A'
                 key3=restrain_keys[0] #'constrained_dih'
                 key4=restrain_keys[1] #'constrained_dih_values'
                 current_fixed=[(m,dkey,val2[m][key3]) for m in my_mol_names if m in val2.keys()]
                 current_fixed_vals=[(m,dkeyv,val2[m][key4]) for m in my_mol_names if m in val2.keys()]              
                 fixed_indices.extend(current_fixed)
                 fixed_vals.extend(current_fixed_vals) 
                            
              current_eners=[(m,ekey,val2[m][key1]) for m in my_mol_names if m in val2.keys()]
              current_conv=[(m,ckey,val2[m][key2]<=self.settings.fmax) for m in my_mol_names if m in val2.keys()]
    
              eners.extend(current_eners)
              conv.extend(current_conv)
           
          val_dict=dict()
          for m in my_mol_names:
              moldict=dict()            
              for i,e in enumerate(eners):
                  if(e[0]==m):
                     moldict[e[1]]=e[2]
                     moldict[conv[i][1]]=conv[i][2]
                     if(self.settings.restrain):
                        moldict[fixed_indices[i][1]]=fixed_indices[i][2]
                        moldict[fixed_vals[i][1]]=fixed_vals[i][2]
              
              #rearrange to have certain order
              cdict=dict()
              e_list=[]
              for k,v in moldict.items(): 
                  if('Converged' not in k and 
                     restrain_keys[0] not in k and
                     restrain_keys[1] not in k): 
                     cdict[k]=v
                     if('ensemble' not in k): e_list.append(v)
  
              for k,v in moldict.items(): 
                  if('Converged' in k): cdict[k]=v
                     
              if(self.settings.do_qbc):
                  e_std=np.std(e_list)
                  cdict['E_std_hartrees']=e_std
                  cdict['E_std_kcal']=e_std*self.h2kcal
              
              for k,v in moldict.items(): 
                  if(restrain_keys[1] in k): cdict[k]=v
              for k,v in moldict.items(): 
                  if(restrain_keys[0] in k): cdict[k]=v
                                                     
              val_dict[m]=cdict    

          out_dict[fname]=val_dict

      return  out_dict 

           
  def run(self):
  
      if(self.config is None and self.settings is None):
         print('Error: there is no settings file is provided with --config', file=sys.stdout , flush=True)
         sys.exit(-1)

      if(self.settings is None):
         self.settings=optimization_settings() 
         self.settings.read_config(self.config)
      
      if(self.settings.logger_f is not None):
         old_stdout = sys.stdout
         log_file = open(self.settings.logger_f,"w")
         sys.stdout = log_file
      
      if(self.wrtheader):
         pergamonn_header()
      
      #get calculators, model names and file names
      #self.get_calculators()
      self.get_models()                           

      
      if(self.wrtheader):
         self.write_header()  

      if not os.path.exists(self.settings.savedir): 
          os.mkdir(self.settings.savedir)      

      if(not os.path.exists(self.settings.batch_config['local_dir'])): 
            os.mkdir(self.settings.batch_config['local_dir'])       

      if(not self.settings.restrain): 
         out_dict,min_files=self.perform_local_opt()
         
      else: 
         out_dict,min_files=self.perform_restrained_opt()

      empty_dict=False 
      for k,v in out_dict.items():
          for k2,v2 in v.items():
              if(len(v2)==0): 
                 empty_dict=True
                 
      #pr=json.dumps(out_dict,indent=2)
      #print(pr)     
      if(not empty_dict):                        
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
    
         
         
         
         
      
