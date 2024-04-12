import os
import sys
import glob
import io
import yaml
import json
import torch
import psutil

import warnings
warnings.filterwarnings("ignore")

class calculation_settings():

    def __init__(self):
    
       self._device='cpu' 
       self.gpuid=0
       
       self.calc='binding'
       #if energies will be compute only for pose conformer
       self.from_pose=True
       #only interaction E, not full binding
       self.only_inter=False 
       #optimize ligand inside pocket
       self.opt_in_pocket=False
       
       #perform additional calculation with restrained min conformer
       self.inter_from_restrain=False
       
                     
       #neural network settings
       self.nnp='aimnet'   #nnp
       self.engine='AIMNET'  
       self.gas_model_name='b973c'    
       self.calculator_gas=None  
       
       self.sol_model_name='b973c_cpcm'
       self.calculator_sol=None
       self.calculator_sol_nb=None
       
              
       #model specific settings
       self.egas=True
       self.isensemble=True
       self.do_qbc=False
       self.model_no=0
       
       #protein settings
       self.cutoff=3.0 #freeze atoms if distance is larger than this
       self.sphere=True
       self.use_substruct=False
       self.substruct_cutoff=8.0
       self.pocket_dir=os.getcwd()+'/min_pocket'
       
                     
       #hetero atom settings
       self.keep_het=None
       self.keep_wat=None
       self.add_chg=0.0

       #directory & file settings
       self.parentdir=''
       self.outdir=None
       self.savedir=None
        
       self.pdbdir=None
       self.pdbfiles=None
              
       self.ligdir=None
       self.ligfiles=None
       
       self.ligpdbdir=None
       self.ligpdbfiles=None

       #optimization settings
       self.fmax_conformer= 0.004
       self.fmax_pocket=0.01 
              
       #for constrained minimization
       self.epsilon=1.e-7
       self.keep_aselogs=False
       self.restrain_dir=os.getcwd()+'/min_restrain'

       #for batch optimization      
       self.frms= 0.002
       self.emax=5 #ecut?
       
       self.pre_fmax=0.01
       self.pre_frms=0.005
       self.pre_emax=10.0


       self.max_iter=200
       self.opt_steps=50

       self.batchsize_atoms=24576
       self.device=torch.device(f"{self._device}")
       self.global_dir=os.getcwd()+'/min_global'
       self.local_dir=os.getcwd()+'/min_local'          

       self.restrain_config=None
       self.batch_config=None
       self.pocket_min_config=None

       #outputs
       self.box_atoms_dict=None
       self.box_atoms_json=None
       self.jsonfile=None
       self.logger_f=None              
         
    def read_config(self,config_file):
         config = yaml.load(open(config_file).read(), Loader=yaml.SafeLoader)
        
         if('calc_type' in config.keys()): self.calc=config['calc_type'] 
         if('logfile' in config.keys()): self.logger_f=config['logfile']           
        
         '''
         #--------------------------------------------
         # DIRECTORIES
         #--------------------------------------------    
         '''
         #Parent dir
         #directory containing all subfolders
         #if this is in the yaml file all sub directories 
         #will be set to under this
         if ('parentdir' in config.keys()): 
             self.parentdir=config['parentdir']
         else:
             self.parentdir=os.getcwd()    
          
         #--------------------------------------------     
         #Complex PDB directory
         if('pdbdir' not in config.keys() and 
            'pdbfile' not in config.keys()):   
            print("@ ERROR: Please provide complex", file=sys.stdout , flush=True)
            print("         pdb directory in config file", file=sys.stdout , flush=True)
            print("         pdbdir: 'pdb_directory_path'", file=sys.stdout , flush=True)
            print("         or", file=sys.stdout , flush=True)
            print("         pdbfile: 'pdb_file'", file=sys.stdout , flush=True)
            sys.exit(-1)        
              
         elif('pdbdir' in config.keys()): 
             pdbdir=str(config['pdbdir'])
             self.pdbdir=os.path.join(self.parentdir,pdbdir)
             self.pdbfiles=[]
             for f in glob.glob1(self.pdbdir,"*.pdb"):
                 #pdbfiles.append(pdbdir+'/'+f)
                 #self.pdbfiles.append(f)
                 self.pdbfiles.append(os.path.join(self.pdbdir,f))
                      
         elif('pdbfile' in config.keys()): 
             #if (self.pdbdir is None): self.pdbdir=os.getcwd()
             #self.pdbfiles=config['pdbfile']
             infile=config['pdbfile']
             ap=os.path.abspath(infile) 
             d=os.path.dirname(ap)

             self.pdbfiles=[ap]
             self.pdbdir=d
                          
         #print(self.pdbfiles)
         #--------------------------------------------
         #Ligand SDF directory
         if('ligdir' not in config.keys() and 
            'in_sdf' not in config.keys()):   
            print("@ ERROR: Please provide ligand", file=sys.stdout , flush=True)
            print("         sdf directory in config file", file=sys.stdout , flush=True)
            print("         ligdir: 'sdf_directory_path'", file=sys.stdout , flush=True)
            print("         or", file=sys.stdout , flush=True)
            print("         ligfile: 'ligand_file'", file=sys.stdout , flush=True)
            sys.exit(-1)         
              
         elif('ligdir' in config.keys()): 
             ligdir=str(config['ligdir'])
             self.ligdir=os.path.join(self.parentdir,ligdir)
             #self.ligdir=os.path.join(self.parentdir,config['ligdir'])
             self.ligfiles=[]
             for f in glob.glob1(self.ligdir,"*.sdf"):
                 self.ligfiles.append(os.path.join(self.ligdir,f))     
                 
         elif('in_sdf' in config.keys()): 
             #if (self.ligdir is None): self.ligdir=os.getcwd()
             infile=config['in_sdf']
             ap=os.path.abspath(infile) 
             d=os.path.dirname(ap)

             self.ligfiles=[ap]
             self.ligdir=d
             #self.ligfiles=config['in_sdf'].split(',')
             
         else:
             self.ligdir=self.pdbdir
             self.ligfiles=[]
             for f in glob.glob1(self.ligdir,"*.sdf"):
                 self.ligfiles.append(os.path.join(self.ligdir,f))                
         #--------------------------------------------   
                
         #Output Directory where intermediate files are written
         #we first need calc_type to decide if there is error
         #if calc_type is sp an output directory 
         #is not created so we dont need outdir

         if((self.calc=='min' or self.calc=='inter_opt' or self.calc=='binding') and
            ('outdir' not in config.keys() and 
             self.parentdir=='')):               
            print("@ ERROR: Please provide output directory", file=sys.stdout , flush=True)
            print("         where subfolder of runs will be created", file=sys.stdout , flush=True)
            print("         outdir: 'output_directory_path'", file=sys.stdout , flush=True)
            sys.exit(-1)     
            
         elif('outdir' in config.keys()): 
             self.outdir=os.path.join(self.parentdir,config['outdir'])
         else:
             self.outdir=self.parentdir    
         #-------------------------------------------- 
                
         #Save Directory     
         if('savedir' in config.keys()): 
             sdir=config['savedir']
             
             if(len(sdir.split('/'))>1):
                #if it is actually full path 
                self.savedir=sdir 

             else: 
                #under parentdir
                self.savedir=os.path.join(self.parentdir,sdir)
  
                                       
         '''
         #--------------------------------------------
         # RUN SETTINGS
         #--------------------------------------------    
         '''                     
         #device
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
             
         #binding specific terms
         if('from_pose' in config.keys()): 
             #if energies will be compute only for pose conformer
             self.from_pose=config['from_pose']
         if('only_inter' in config.keys()):
             self.only_inter=config['only_inter']

         if('opt_in_pocket' in config.keys()): 
             #if energies will be compute only for pose conformer
             self.opt_in_pocket=config['opt_in_pocket']

         if('inter_from_restrain' in config.keys()): 
             #if energies will be compute only for pose conformer
             self.inter_from_restrain=config['inter_from_restrain']
             


         #neural network settings
         if(self.nnp=='ani'): self.engine='ANI2x'
         if(self.nnp=='aimnet'): self.engine='AIMNET'   
         
         if('model' in config.keys()): self.nnp=config['model']
         #this is to decide if we will use aimnet ensemble model or not
         if('ensemble' in config.keys()): 
            self.isensemble=config['ensemble'] 
         if('Egas' in config.keys()): 
            self.egas=config['Egas']
         elif('egas' in config.keys()): 
            self.egas=config['egas']            
            
         if('gas_model_name' in config.keys()): self.gas_model_name=config['gas_model_name']
         if('model_no' in config.keys()): self.model_no=config['model_no'] 
         #if('do_qbc' in config.keys()): self.do_qbc=config['do_qbc'] 

         
         

         #protein settings
         if('cutoff' in config.keys()): self.cutoff=float(config['cutoff'])
         if('spherical_selection' in config.keys()): self.sphere=config['spherical_selection']

         if('use_substruct' in config.keys()): self.use_substruct=config['use_substruct']
         if('substruct_cutoff' in config.keys()): self.substruct_cutoff=config['substruct_cutoff']
         #This is going to be used for step-wise interaction energy calculations
         if('box_atoms' in config.keys()):
             self.box_atoms_json=config['box_atoms']
             if(os.path.exists(self.box_atoms_json)):
                with open(self.box_atoms_json) as f_in:
                    self.box_atoms_dict=json.load(f_in)
                                    
         #hetero atom settings
         #this is if we have extra charge due to a coenzyme etc
         #that we cannot compute simply by apo-protein
         #and ligand sdf file
         if('add_chg' in config.keys()): self.add_chg=float(config['add_chg'])
         if('keep_het' in config.keys()): self.keep_het=config['keep_het']                
         if('keep_wat' in config.keys()): 
            self.keep_wat=config['keep_wat']  
            
                                                    

         #optimization settings
         if('fmax_conformer' in config.keys()): self.fmax_conformer=float(config['fmax_conformer'])
         elif('fmax' in config.keys()): self.fmax_conformer=float(config['fmax'])
         
         if('fmax_pocket' in config.keys()): self.fmax_pocket=float(config['fmax_pocket'])
         
         
         if('emax' in config.keys()): emax=float(config['emax']) #i.e 0.003 
         if('frms' in config.keys()): self.frms=float(config['frms']) 
         if('pre_fmax' in config.keys()): self.pre_fmax=float(config['pre_fmax'])
         if('pre_frms' in config.keys()): self.pre_fmax=float(config['pre_frms'])
         if('pre_emax' in config.keys()): self.pre_fmax=float(config['pre_emax'])         

         
         if('max_iter' in config.keys()): max_iter=float(config['max_iter']) 
         if('opt_steps' in config.keys()): self.opt_steps=float(config['opt_steps'])       
               

         
         if((self.calc=='binding') and 'savedir' not in config.keys()): 
            if(self.egas):
               if(self.opt_in_pocket):
                   tailstr=str(self.nnp)
                   if(self.nnp=='aimnet'): tailstr=str(self.nnp)+'_ens_nb'
                   sdirn='binding_optimization_fmax_'+str(self.fmax_pocket)+"_rcut_"+str(self.cutoff)+"_"+"sp_gas_"+str(tailstr)
                   
               else:
                   sdirn='binding_sp_gas_'+str(tailstr)
                   
               self.savedir=os.path.join(self.outdir,sdirn)
               
            else:
               sdirn='binding_optimization_fmax_'+str(self.fmax)+"_rcut_"+str(self.cutoff)+"_"+str(tailstr)
               self.savedir=os.path.join(self.outdir,sdirn)

          
         if('global_dir' in config.keys()): 
        
            if('/' not in config['global_dir']):
                self.global_dir=os.path.join(self.parentdir,config['global_dir'])
            else:
                self.global_dir=config['global_dir']   

         if('local_dir' in config.keys()): 

            if('/' not in config['local_dir']):
                self.local_dir=os.path.join(self.parentdir,config['local_dir'])
            else:
                self.local_dir=config['local_dir']  

         if('restrain_dir' in config.keys()): 

            if('/' not in config['restrain_dir']):
                self.restrain_dir=os.path.join(self.parentdir,config['restrain_dir'])
            else:
                self.restrain_dir=config['restrain_dir']  
                                                   
         if('pocket_dir' in config.keys()): 

            if('/' not in config['pocket_dir']):
                self.pocket_dir=os.path.join(self.parentdir,config['pocket_dir'])
            else:
                self.pocket_dir=config['pocket_dir']  



         if('json_out' in config.keys()): 
             self.jsonfile=os.path.join(self.savedir,config['json_out'])
         if('keep_aselogs' in config.keys()): self.keep_aselogs=config['keep_aselogs']



         bdir=os.path.join(self.savedir,self.restrain_dir.split('/')[-1])
         self.restrain_dir=bdir

         ldir=os.path.join(self.savedir,self.local_dir.split('/')[-1])
         self.local_dir=ldir      

         gdir=os.path.join(self.savedir,self.global_dir.split('/')[-1])
         self.global_dir=gdir      
    
         pdir=os.path.join(self.savedir,self.pocket_dir.split('/')[-1])
         self.pocket_dir=pdir
                              
         restrain_config={'in_sdf': self.ligfiles,
                          'nnp': self.nnp,
                          'calculator': None,
                          'epsilon':self.epsilon,
                          'keep_aselogs': self.keep_aselogs,
                          'bound_dir': self.restrain_dir,
                          'fmax': self.fmax_conformer}
        
                                       
         batch_config = {"opt_steps": int(self.opt_steps), 
                         "max_iter": int(self.max_iter),
                         "fmax": self.fmax_conformer,  
                         "frms": self.frms,  
                         "ecut": self.emax,
                         "optimizing_engine":self.engine,
                         "batchsize_atoms": self.batchsize_atoms,
                         "device": self.device,
                         "local_dir": self.local_dir,
                         "global_dir": self.global_dir,
                         "pre_fmax": self.pre_fmax,
                         "pre_frms": self.pre_frms,
                         "pre_ecut": self.pre_emax}                       
 
         instant_config = {"in_sdf": None, 
                           "model": self.nnp,
                           "model_name": self.gas_model_name,
                           "device": self.device,
                           'compute_solvation': False,
                           'Esol': True}   

         pocket_min_config={'prot_pdb': None,
                            'ligands_sdf': None,
                            'prot_fname': None,
                            'use_substruct': self.use_substruct,
                            'substruct_cutoff': self.substruct_cutoff, 
                            'is_sphere': self.sphere,
                            'box_info_dict': None,
                            'rcut': self.cutoff,
                            'add_chg': self.add_chg,
                            'calculator': None,
                            'fmax': self.fmax_pocket,                            
                            'model': self.nnp, 
                            'savedir': self.pocket_dir,                           
                            'keep_aselogs': self.keep_aselogs} 
                            
                                                      
         self.restrain_config=restrain_config
         self.batch_config=batch_config
         self.pocket_min_config=pocket_min_config
         if(self.opt_in_pocket): self.from_pose=False
         

 

            
         
            
