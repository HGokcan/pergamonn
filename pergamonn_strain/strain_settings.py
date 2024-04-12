import torch
import sys,os
import numpy as np
import yaml
import psutil

import warnings
warnings.filterwarnings("ignore")

from aimnet_models.get_calculators import get_calculator
#from compute_strain_energy.aimnet_calculator import AIMNet2Calculator

class strain_settings():
    def __init__(self, in_config=None,calculator=None, insdf=None,
                 write_header=True):
    
        self.input_sdf=insdf
        self.write_header=write_header
        
        self.config=in_config
        self.constrain=True
        self.gpuid=0
        self._device='cpu'
        self.nnp='aimnet'
        self.engine='AIMNET'
        
        #for constrained minimization
        self.epsilon=1.e-7
        self.keep_aselogs=True
        self.bound_dir=os.getcwd()+'/min_bound/'
        
        
        #for batch optimization
        self.fmax= 0.003
        self.frms= 0.002
        self.pre_fmax=0.01
        self.pre_frms=0.005
        self.pre_emax=10.0
        self.max_iter=100
        self.emax=5 #ecut?
        self.opt_steps=50

        self.batchsize_atoms=24576
        self.device=torch.device(f"{self._device}")
        self.global_dir=os.getcwd()+'/min_global/'
        self.local_dir=os.getcwd()+'/min_local/'       
           
        #
        self._oeconfs=False
        self.nconf_max=5000
        self.confdir=os.getcwd()+"/conformers/"
        self.conformer_engine='omega'
        self._conformer_device='cpu'
        self.conformer_device=torch.device(f"{self._conformer_device}")
        self.conformer_use_gpu=False
        
        #
        self.infname=None
        self.in_sdf=None
        self.jsonfile=None
        self.logger_f=None
        
        self.workdir=None
        self.clean_all=False # if true remove output sdfs and folders
        self.clean_conf=False # if true remove generated conformers and folder
        self.write_json=True
     
        
        if(calculator is None):
           """
           model=os.path.join(os.path.dirname(__file__),'b973c_cpcm_ens_f.jpt')
           aimnet = torch.jit.load(model)   
           for p in aimnet.parameters():
               p.requires_grad_(False)
           self.calculator= AIMNet2Calculator(aimnet)
           """
           sol_model_name='b973c_cpcm'
           gas_model_name='b973c_gas'
           get_models=get_calculator(self.nnp,
                                     sol_model_name=sol_model_name,
                                     gas_model_name=gas_model_name,
                                     esol=True,
                                     egas=False,
                                     isensemble=True,
                                     model_no=None,
                                     is_qbc=False,
                                     is_NB=False)  
                                   

           calculator,model_file_names=get_models.run()
           #print(calculator)
           self.calculator=calculator[0]
      
        
        else:
           self.calculator=calculator
           
        self.calc='strain'
               
        
    def read(self):

        if(self.config is None):
           print('YOU SHOULD PROVIDE A CONFIG FILE', file=sys.stdout , flush=True)
           print('EXITING THE PROGRAM...', file=sys.stdout , flush=True)
           sys.exit(-1)
           
        config = yaml.load(open(self.config).read(), Loader=yaml.SafeLoader)
        if(self.input_sdf is None and 'in_sdf' not in config.keys()):
           print('PLEASE PROVIDE AN INPUT SDF WITH in_sdf IN CONFIG FILE', file=sys.stdout , flush=True)
           sys.exit(-1)
        
        if(self.input_sdf is None):   
           self.in_sdf=config['in_sdf']  
        else:
           self.in_sdf=self.input_sdf
              
        self.infname=self.in_sdf.rsplit('.', 1)[0]

        if('workdir' in config.keys()): self.workdir=config['workdir']
        else: 
           self.workdir=os.path.abspath(os.path.join(self.in_sdf, os.pardir))
        
        if('logfile' in config.keys()): 
            
            if('/' not in config['logfile']):
                self.logger_f=os.path.join(self.workdir,config['logfile'])
            else:
                self.logger_f=config['logfile']
        
        
                   
        if(config['model']=='aimnet' or config['model']=='aim'): self.nnp='aimnet'
           
        if('epsilon' in config.keys()): self.epsilon=float(config['epsilon'])
           
        if('out_json' in config.keys()):           
            if('/' not in config['out_json']):
                self.jsonfile=os.path.join(self.workdir,config['out_json'])
            else:
                self.jsonfile=config['out_json']
                
        else: 
           jsonf=self.infname+'_strain.json'
           self.jsonfile=os.path.join(self.workdir,jsonf)
           
           
        if('device' in config.keys()): self._device=config['device']           
        if('conformer_device' in config.keys()): self._conformer_device=config['conformer_device']   
        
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
                      
        if(self._conformer_device=='cpu'):
            batchsize=1024
            self.conformer_device=torch.device(f"{self._conformer_device}")
            t = int(psutil.virtual_memory().total/(batchsize**3))
            self.batchsize_atoms = batchsize * t
       
        if(self._conformer_device=='gpu'):
            self.conformer_device=torch.device(f"cuda:{self.gpuid}")
            self.batchsize_atoms=24576
            self.conformer_use_gpu=True
                   
            


        if('confdir' in config.keys()):  
            if('/' not in config['confdir']):
                self.confdir=os.path.join(self.workdir,config['confdir'])
            else:
                self.confdir=config['confdir']        

            if(not os.path.exists(self.confdir)): os.mkdir(self.confdir)
            
        if('nconf_max' in config.keys()):  
            self.nconf_max=config['nconf_max']  
        if('conformer_engine' in config.keys()): 
            self.conformer_engine=config['conformer_engine']    

        if('fmax' in config.keys()): 
            self.fmax=float(config['fmax'])
  
        if('pre_fmax' in config.keys()): 
            self.pre_fmax=float(config['pre_fmax']) 
           
        if('pre_emax' in config.keys()): 
            self.pre_emax=float(config['pre_emax'])   
       
        if('max_iter' in config.keys()): max_iter=float(config['max_iter'])            
        if('opt_steps' in config.keys()): self.opt_steps=float(config['opt_steps'])       
        if('emax' in config.keys()): emax=float(config['emax']) #i.e 0.003       

        if('frms' in config.keys()): self.frms=float(config['frms']) 

        if('pre_frms' in config.keys()): 
            self.pre_frms=float(config['pre_frms']) 
          
        if('bound_dir' in config.keys()): 
        
            if('/' not in config['bound_dir']):
                self.bound_dir=os.path.join(self.workdir,config['bound_dir'])
            else:
                self.bound_dir=config['bound_dir']   


        if('keep_aselogs' in config.keys()): self.keep_aselogs=config['keep_aselogs']
        
        if('global_dir' in config.keys()): 

            if('/' not in config['global_dir']):
                self.global_dir=os.path.join(self.workdir,config['global_dir'])
            else:
                self.global_dir=config['global_dir']  

        if('local_dir' in config.keys()): 

            if('/' not in config['local_dir']):
                self.local_dir=os.path.join(self.workdir,config['local_dir'])
            else:
                self.local_dir=config['local_dir']  
                                
        
        if(self.nnp=='ani'): self.engine='ANI2x'
        if(self.nnp=='aimnet'): self.engine='AIMNET'
          
        if('clean_all' in config.keys()):
            self.clean_all=config['clean_all']
            
        if('clean_conf' in config.keys()):
            self.clean_conf=config['clean_conf']        
                               
        run_config={'in_sdf': self.in_sdf,
                    'nnp': self.nnp,
                    'jsonfile': self.jsonfile,
                    'device': self.device}

        if(self.device!='cpu'): run_config['gpuid']: self.gpuid
        
        if('calc_type' in config.keys()): self.calc=config['calc_type'] 
        if('write_strain_json' in config.keys()): self.write_json=config['write_strain_json']
                
        conformer_config={'in_sdf': self.in_sdf,
                          'device': self.conformer_device,
                          'use_gpu': self.conformer_use_gpu,
                          'nconf_max': int(self.nconf_max),
                          'confdir': self.confdir,
                          'conformer_engine': self.conformer_engine}
                         
        restrain_config={'in_sdf': self.in_sdf,
                         'nnp': self.nnp,
                         'calculator': self.calculator,
                         'epsilon':self.epsilon,
                         'keep_aselogs': self.keep_aselogs,
                         'bound_dir': self.bound_dir,
                         'fmax': self.fmax}
        
                                           
        batch_config = {"opt_steps": int(self.opt_steps), 
                        "max_iter": int(self.max_iter),
                        "fmax": self.fmax,  
                        "frms": self.frms,  
                        "pre_fmax": self.pre_fmax,
                        "pre_frms": self.pre_frms,
                        "pre_ecut": self.pre_emax, 
                        "ecut": self.emax,
                        "optimizing_engine":self.engine,
                        "batchsize_atoms": self.batchsize_atoms,
                        "device": self.device,
                        "global_dir": self.global_dir,
                        "local_dir": self.local_dir}                       

                
        return run_config,restrain_config,conformer_config,batch_config
        
          


