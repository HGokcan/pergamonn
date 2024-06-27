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

from pergamonn_opt_tools.batched_instantaneous import batched_instantatenous
from aimnet_models.get_calculators import get_calculator
from pergamonn import pergamonn_header

def print_header(config_dict):

    print("""
┬┌┐┌┌─┐┌┬┐┌─┐┌┐┌┬┐┌─┐┌┐┌┌─┐┌─┐┬ ┬┌─┐  ┌─┐┬─┐┌─┐┌─┐┌─┐┬─┐┌┬┐┬┌─┐┌─┐
││││└─┐ │ ├─┤││││ ├─┤│││├┤ │ ││ │└─┐  ├─┘├┬┘│ │├─┘├┤ ├┬┘ │ │├┤ └─┐
┴┘└┘└─┘ ┴ ┴ ┴┘└┘┴ ┴ ┴┘└┘└─┘└─┘└─┘└─┘  ┴  ┴└─└─┘┴  └─┘┴└─ ┴ ┴└─┘└─┘
    """, file=sys.stdout , flush=True) 
    print('---------------------------------------------------------------------------------', file=sys.stdout , flush=True)    
    print("\n\n", file=sys.stdout , flush=True)
    for key,val in config_dict.items():
        print('%-30s : %-50s'%(str(key),str(val)), file=sys.stdout , flush=True)
    print('\n', file=sys.stdout , flush=True)    
    print('---------------------------------------------------------------------------------', file=sys.stdout , flush=True)    
    print("\n\n", file=sys.stdout , flush=True)
    
class calculation_settings():

    def __init__(self):

       self.inpdir=None
       self.inpfiles=None

       self.parentdir=''
       self.savedir=None
       self.logger_f=None

       self.model='aimnet'
       
       self.isensemble=True
       self.model_no=0
       
       self.model_name='b973c'
       self.do_qbc=False
       self._device='cpu'
       self.device=None
       self.batchsize_atoms=1024
       self.jsonfile='pergamonn_instantaneous_results.json'

       self.sol_model_name='b973c_cpcm'
       self.gas_model_name='b973c_gas'
       self.egas=True
       self.esol=False
       self.compute_solvation=False


                
    def read_config(self,config_file):
    
         
         config = yaml.load(open(config_file).read(), Loader=yaml.SafeLoader)

         if('logfile' in config.keys()): self.logger_f=config['logfile']    
         if ('parentdir' in config.keys()): 
             self.parentdir=config['parentdir']
         else:
             self.parentdir=os.getcwd()    

         #--------------------------------------------
         #Ligand SDF directory
         if('inpdir' not in config.keys() and 
            'in_sdf' not in config.keys()):   
            print("@ ERROR: Please provide ligand", file=sys.stdout , flush=True)
            print("         sdf directory in config file", file=sys.stdout , flush=True)
            print("         inpdir: 'sdf_directory_path'", file=sys.stdout , flush=True)
            print("         or", file=sys.stdout , flush=True)
            print("         ligfile: 'ligand_file'", file=sys.stdout , flush=True)
            sys.exit(-1)         
              
         elif('inpdir' in config.keys()): 
             inpdir=str(config['inpdir'])
             self.inpdir=os.path.join(self.parentdir,inpdir)
             #self.inpdir=os.path.join(self.parentdir,config['inpdir'])
             self.inpfiles=[]
             for f in glob.glob1(self.inpdir,"*.sdf"):
                 self.inpfiles.append(self.inpdir+'/'+f)     
                 
         elif('in_sdf' in config.keys()): 
             if (self.inpdir is None): self.inpdir=os.getcwd()
             self.inpfiles=config['in_sdf'].split(',')
         
         else:
             self.inpdir=self.pdbdir
             self.inpfiles=[]
             for f in glob.glob1(self.inpdir,"*.sdf"):
                 self.inpfiles.append(f)                
         #print('self.inpfiles',self.inpfiles)
         #Save Directory     
         if('savedir' in config.keys()): 
             sdir=config['savedir']
             #print('sdir',sdir)
             if(type(sdir.split('/'))==list):
                #if it is actually full path 
                self.savedir=sdir 
             else: 
                #under parentdir
                self.savedir=os.path.join(self.parentdir,sdir)
             #print('savedir0',self.savedir)
         else:
           self.savedir=self.parentdir
           #print('savedir',self.savedir)
           
         if('model' in config.keys()): self.model=config['model']  
         
         if('model_name' in config.keys()): 
             self.model_name=config['model_name'] 
             self.sol_model_name=self.model_name+'_cpcm'
             self.gas_model_name=self.model_name+'_gas'
          
         if('ensemble' in config.keys()): self.isensemble=config['ensemble']
         if('model_no' in config.keys()): self.model_no=config['model_no']
         
         if('do_qbc' in config.keys()): self.do_qbc=config['do_qbc'] 
         
         if('json_out' in config.keys()): 
             self.jsonfile=os.path.join(self.savedir,config['json_out'])                 

         if('device' in config.keys()): self._device=config['device'] 

         if(self._device=='cpu'):
             batchsize=1024
             self.device=torch.device(f"{self._device}")
             t = int(psutil.virtual_memory().total/(batchsize**3))
             self.batchsize_atoms = batchsize * t
       
         if(self._device=='gpu'):
             self.device=torch.device(f"cuda:{gpuid}")
             self.batchsize_atoms=24576
            
         if('gpuid' in config.keys()): 
             self.gpuid=int(float(config['gpuid']))
             self.device=torch.device(f"cuda:{self.gpuids}")
        
 
         if('compute_solvation' in config.keys()): 
             self.compute_solvation=config['compute_solvation']                          
                                      
         if('Egas' in config.keys()): 
             self.egas=config['Egas']    
         if('Esol' in config.keys()): 
             self.esol=config['Esol']   
                      
         if(self.compute_solvation):  
            self.esol=True   
            self.egas=True
            
         if(not self.egas): 
            self.esol=True
            self.do_qbc=False
            self.isensemble=True
            
         if(self.do_qbc):  self.isensemble=True   
                                   
class calc_instantaneous:

  def __init__(self,config=None, 
                    config_dict=None,
                    logfile=None):
                   
      self.config=config
      self.config_dict=config_dict
      self.settings=None
      self.logfile=logfile
      self.modelnames=None
      self.write_header=True
      self.json_out=True
      
      self.h2kcal=627.51
      
  def run(self):
  
      if(self.config is None and self.config_dict is None):
         print('Error: there is no settings file is provided with --config', file=sys.stdout , flush=True)
         sys.exit(-1)

      if(self.config is not None):
         self.settings=calculation_settings() 
         self.settings.read_config(self.config)    
      
      if(self.settings.logger_f is not None):
         old_stdout = sys.stdout
         log_file = open(self.settings.logger_f,"w")
         sys.stdout = log_file
      
      pergamonn_header()
      print_config=dict()
      
      print_config['input directory']=self.settings.inpdir.split('/')[-1]     
      print_config['input files']=[f.split('/')[-1] for f in self.settings.inpfiles]     
      print_config['egas']=self.settings.egas  
      print_config['esol']=self.settings.esol  
      print_config['compute solvation']=self.settings.compute_solvation          
      print_config['ensemble']=self.settings.isensemble
      print_config['do qbc']=self.settings.do_qbc
      print_config['output directory']=self.settings.savedir
      print_config['output json']=self.settings.jsonfile.split('/')[-1]
      
       
      
      calc_config=dict()
      calc_config['is_NB']=False          
      calc_config['egas']=self.settings.egas           
      calc_config['isensemble']=self.settings.isensemble
      calc_config['is_qbc']=self.settings.do_qbc 
      
      if(not self.settings.compute_solvation):
         if(not self.settings.esol): self.model_names=[self.settings.gas_model_name]
         elif(not self.settings.egas): self.model_names=[self.settings.sol_model_name]
         else: self.model_names=[self.settings.sol_model_name,self.settings.gas_model_name]
      else:
         self.model_names=[self.settings.sol_model_name,self.settings.gas_model_name]
                  
      get_models=get_calculator(self.settings.model,
                                   sol_model_name=self.settings.sol_model_name,
                                   gas_model_name=self.settings.gas_model_name,
                                   esol=self.settings.esol,
                                   egas=self.settings.egas,
                                   isensemble=self.settings.isensemble,
                                   model_no=self.settings.model_no,
                                   is_qbc=self.settings.do_qbc,
                                   is_NB=False)  
                                   

      _calc,self.model_file_names=get_models.run()
      #print('self.model_file_names = ',self.model_file_names,file=sys.stdout , flush=True)
      #print('self.model_names = ',self.model_names,file=sys.stdout , flush=True)
      
      if(self.settings.compute_solvation and not self.settings.do_qbc):
         print_config['solvent model']=self.model_names[0]
         print_config['gas model']=self.model_names[1]
         
      if(not self.settings.compute_solvation):
         print_config['gas model']=self.model_names[0]   
         
      print_header(print_config)
      
      
      if(self.settings.do_qbc):
         qbc_models=self.model_file_names[-4:]
         if(self.settings.compute_solvation): headstr=self.model_names[1]
         else: headstr=self.model_names[0]
         new_mnames=[headstr+'_'+m.split('.')[0].split('_')[-1] for m in qbc_models]
         self.model_names.extend(new_mnames)

      if not os.path.exists(self.settings.savedir): 
          os.mkdir(self.settings.savedir)      
      
      batch_config = {"batchsize_atoms": self.settings.batchsize_atoms,
                      "optimizing_engine":self.settings.model.upper()} 
 
      #print(self.model_names)
      #print(self.model_file_names)       
         
      out_dict=dict()                  
      for file in self.settings.inpfiles:
          result_dict=dict()
          
          results=[]
          current_dict=dict() 
          #result_dict=dict()
          for i,modelf in enumerate(self.model_file_names): 
                   
                    
              calculator=batched_instantatenous(file,
                                                self.settings._device,
                                                config=batch_config,
                                                model_file=modelf)
              result=calculator.run()
              if(i==0):wrtmol=result  
              
              mname=self.model_names[i]   
              #print(modelf,mname)  
              molnames=[]
              for mol in result:
                  mykey=mol.title
                  if(mykey not in current_dict.keys()):
                     current_dict[mykey]=[]

                  cdict=dict()
                  cdict['E_'+str(mname)+'_hartrees']=float(mol.data['E_tot'])
                  ##cdict[mykey+'_E_'+str(mname)+'_kcal']=float(mol.data['E_tot'])*self.h2kcal
                  pc=mol.data['partial_charges'].strip('[').strip(']')
                  pc_list=pc.split(' ')
                  pc_list_s=[ch.strip() for ch in pc_list if ch!='']
                  partial_charges=[float(ch.strip()) for ch in pc_list_s]
                  
                  cdict['atomic_charges_'+str(mname)]=partial_charges #mol.data['partial_charges']
                  current_dict[mykey].append(cdict)
                  

          for mol,eners in current_dict.items():
              molkey=mol
              cdict=dict()
              model_e=[]
              for enerdict in eners:
                  for k,val in enerdict.items():
                      cdict[k]=val
                      if(k.split('_')[-1]=='hartrees' and 
                         k.split('_')[-2]!='gas' and 
                         'cpcm' not in k.split('_')):
                         model_e.append(float(val))
  
                      if(self.settings.compute_solvation):
                         if(k.split('_')[-1]=='hartrees' and 
                            k.split('_')[-2]=='gas'): energas=val
                             
                         if(k.split('_')[-1]=='hartrees' and 
                            k.split('_')[-2]=='cpcm'): enersol=val
                            
                                                                    
              model_e=np.array(model_e)
              model_e_std=np.std(model_e)
              if(self.settings.do_qbc):
                 cdict['Egas_std_hartrees']=model_e_std 
                 cdict['Egas_std_kcal']=model_e_std*self.h2kcal   
              
              if(self.settings.compute_solvation):
                 #cdict['E_solvation_hartrees']=energas-enersol
                 #cdict['E_solvation_kcal']=(energas-enersol)*self.h2kcal
                 cdict['E_solvation_hartrees']=enersol-energas
                 cdict['E_solvation_kcal']=(enersol-energas)*self.h2kcal
                                  
              result_dict[molkey]=cdict

          #pr=json.dumps(result_dict,indent=2)
          #print(pr)
          dkey=file.split('/')[-1].split('.')[0]
          out_dict[dkey]=result_dict
                       
          inp_type=file.split('.')[-1]
          mols = list(pybel.readfile(inp_type, file))     
          fname=file.split('/')[-1].split('.')[0]+'_result.'+file.split('.')[1]
          fout=self.settings.savedir+'/'+fname

          with open(fout, 'w') as f_out:
               for mol in mols:
                   moldict=result_dict[mol.title]
                   for key,val in moldict.items():
                       mol.data[key]=val
                       
                   f_out.write(mol.write(file.split('.')[1]))
         
                              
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
         
         
         
         
         
         
      