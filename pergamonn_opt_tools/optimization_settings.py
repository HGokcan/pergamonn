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

class optimization_settings():

    def __init__(self):

       self.inpdir=None
       self.inpfiles=None

       self.parentdir=''
       self.savedir=None
       self.logger_f=None

       self.model='aimnet'
       self.engine='AIMNET'
       self.model_name='b973c'
       self.gas_model_name='b973c_gas'
       self.sol_model_name='b973c_cpcm'
       
       self.pes=False
       self.restrain=False
       self.restrain_dih=None
       self.restrain_ang=None
       self.restrain_bond=None
       
       self.isensemble=True
       self.single_model=False
       self.model_no=0
       self.do_qbc=False
       
       self.egas=True
       self.esol=False

       self.jsonfile='pergamonn_optimization_results.json'

       #for constrained minimization
       self.epsilon=1.e-7
       self.keep_aselogs=False
        
       #for batch optimization
       
       self.fmax= 0.003
       self.frms= 0.002
       
       self.max_iter=100
       self.opt_steps=50

       self._device='cpu'
       self.gpuid=0
       self.device=None
       self.batchsize_atoms=102
       self.device=torch.device(f"{self._device}")
       self.global_dir=os.getcwd()+'/min_global/'
       self.min_dir=os.getcwd()+'/min_local/'          

       self.restrain_config=None
       self.batch_config=None
       
       #for pes calculations
       self.scan_step=int(10)
       self.scan_max_val=None
       self.scan_min_val=None
                                     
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
            print("         molfile: 'ligand_file'", file=sys.stdout , flush=True)
            sys.exit(-1)         
              
         elif('inpdir' in config.keys()): 
             inpdir=str(config['inpdir'])
             self.inpdir=os.path.join(self.parentdir,inpdir)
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
         
         #Save Directory     
         if('savedir' in config.keys()): 
             sdir=config['savedir']
             if(len(sdir.split('/'))>1):
                #if it is actually full path 
                self.savedir=sdir 
             else: 
                #under parentdir
                self.savedir=os.path.join(self.parentdir,sdir)

         else:
           self.savedir=self.parentdir
           
         if('model' in config.keys()): self.model=config['model']  
         
         if('model_name' in config.keys()): 
             self.model_name=config['model_name'] 
             self.sol_model_name=self.model_name+'_cpcm'
             self.gas_model_name=self.model_name+'_gas'
          
         if('ensemble' in config.keys()): self.isensemble=config['ensemble']
         if('single_model' in config.keys()): self.single_model=config['single_model']
         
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
             self.device=torch.device(f"cuda:{self.gpuid}")
             self.batchsize_atoms=24576
            
         if('gpuid' in config.keys()): 
             self.gpuid=int(float(config['gpuid']))
             self.device=torch.device(f"cuda:{self.gpuid}")                      
                                      
         if('Egas' in config.keys()): 
             self.egas=config['Egas']    
         if('Esol' in config.keys()): 
             self.esol=config['Esol']    
         
         if('max_iter' in config.keys()): max_iter=float(config['max_iter'])            
         if('opt_steps' in config.keys()): self.opt_steps=float(config['opt_steps'])
         
         if('fmax' in config.keys()): self.fmax=float(config['fmax'])       
         if('frms' in config.keys()): self.frms=float(config['frms'])

         if('keep_aselogs' in config.keys()): self.keep_aselogs=config['keep_aselogs']
         
         if('pes' in config.keys()): self.pes=config['pes'] 
         if('scan_step' in config.keys()): self.scan_step=float(config['scan_step'])
          
         if('restrain' in config.keys()): self.restrain=config['restrain'] 
         if('restrain_dih' in config.keys()): self.restrain_dih=config['restrain_dih']
         if('restrain_angle' in config.keys()): self.restrain_ang=config['restrain_angle']
         if('restrain_bond' in config.keys()): self.restrain_bond=config['restrain_bond']

         if('scan_max_val' in config.keys()): self.scan_max_val=config['scan_max_val']
         if('scan_min_val' in config.keys()): self.scan_min_val=config['scan_min_val']

              
         if(self.model=='ani'): self.engine='ANI2x'

         if('min_dir' in config.keys()): 
            if('/' not in config['min_dir']):
                self.min_dir=os.path.join(self.savedir,config['min_dir'])
            else:
                self.min_dir=config['min_dir']  
         else:
            if(not self.restrain):
               self.min_dir=os.path.join(self.savedir,'min_local')
            else:
               self.min_dir=os.path.join(self.savedir,'min_restrain')
  
         self.batch_config = {"opt_steps": int(self.opt_steps), 
                              "max_iter": int(self.max_iter),
                              "fmax": self.fmax,  
                              "frms": self.frms,  
                              "optimizing_engine":self.engine,
                              "batchsize_atoms": self.batchsize_atoms,
                              "device": self.device,
                              "local_dir": self.min_dir}       
          
                                
         self.restrain_config={'in_sdf': self.inpfiles,
                               'nnp': self.model,
                               'calculator': None,
                               'epsilon':self.epsilon,
                               'keep_aselogs': self.keep_aselogs,
                               'bound_dir': self.min_dir,
                               'fmax': self.fmax,
                               'outsdf': None,
                               'workdir': self.min_dir}
         
         if(self.pes): 
             self.restrain=True   
             self.do_qbc=False
             self.single_model=False
             self.isensemble=True
                
             if(self.restrain_dih is None and 
                self.restrain_ang is None and
                self.restrain_bond is None):
                print('You requested to perform PES calculations', file=sys.stdout , flush=True)
                print('but cannot find indices in config file.', file=sys.stdout , flush=True)
                print('Please provide them with restrain_dih/restrain_angle/restrain_bond keyword.', file=sys.stdout , flush=True)
                sys.exit(-1)
                       
         if(self.restrain_dih is not None):
              self.restrain_config['restrain_dih']=self.restrain_dih
              self.scan_step=int(self.scan_step)
              if(self.scan_max_val is None):
                 self.scan_max_val=180
              if(self.scan_min_val is None):   
                 self.scan_min_val=-180
              
         if(self.restrain_ang is not None):
              self.restrain_config['restrain_ang']=self.restrain_ang
              self.scan_step=int(self.scan_step)
              if(self.scan_max_val is None):
                 self.scan_max_val=150
              if(self.scan_min_val is None):
                 self.scan_min_val=30
                            
         if(self.restrain_bond is not None):
              self.restrain_config['restrain_bond']=self.restrain_bond       
              self.scan_step=0.1       
              if(self.scan_max_val is None):
                 self.scan_max_val=1.6
              if(self.scan_min_val is None):
                 self.scan_min_val=0.6

         if(self.scan_max_val is None):
            self.scan_max_val=180
         if(self.scan_min_val is None):   
            self.scan_min_val=-180
                                                            
         #Make sure at least one of them is correct   
         if(not self.egas): 
            self.esol=True
            self.do_qbc=False
            self.isensemble=True
            self.single_model=False
            
         if(not self.esol): 
            self.egas=True
          
         if(not self.isensemble and not self.do_qbc):  
            self.single_model=True
            
         if(self.do_qbc): self.single_model=False  


