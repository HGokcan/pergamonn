import os,sys
import numpy as np
import torch

from rdkit import Chem
#from pergamonn_strain.batchopt import optimizing
from pergamonn_opt_tools.batchopt import optimizing

class local_min_finder():
    def __init__(self, in_sdf,in_config=None,model_file=None,
                       calculator=None, pad_tensors=False,
                       file_tail=None):
    
       self.config=in_config
       self.in_sdf=in_sdf
       self.is_global=False
       self.model_file=model_file
       self.calculator=calculator
       self.pad_tensors=pad_tensors
       if(file_tail is None):
          self.file_tail='.sdf'
       else:
          self.file_tail="_"+file_tail+".sdf"
       
       hartree2ev = 27.211386245988
       self.ev2Eh=1/hartree2ev

    def run(self):
        if(self.in_sdf is None):
           print('PLEASE PROVIDE AND INPUT SDF', file=sys.stdout , flush=True)
           sys.exit(-1)       

        fname=self.in_sdf.split('.')[0].split('/')[-1]
        ligname=fname #.split('_conformers')[0] 

        all_min_sdf=self.config['local_dir']+'/'+fname+"_local_min"+self.file_tail
           
        optimizer = optimizing(self.in_sdf, 
                               self.config["device"], 
                               self.config,
                               model_file=self.model_file,
                               calculator=self.calculator,
                               is_global=self.is_global,
                               pad_tensor=self.pad_tensors)
                               
        optconfs,finished=optimizer.run()   

        local_eners_dict=dict()
        if(os.path.exists(all_min_sdf)): os.remove(all_min_sdf)

        with open(all_min_sdf, 'w') as f:
             for mol in optconfs:
                f.write(mol.write('sdf')) 
               
                current_dict=dict()
                current_dict['local_final_fmax_eV/A']=float(mol.data['fmax'])
                current_dict['local_energy_hartree']=float(mol.data['E_tot'])
                #if('inchikey' in mol.data.keys()): #this somehow gives error 
                #current_dict['inchikey']=mol.data['inchikey']
                  
                local_eners_dict[mol.title]=current_dict

        
        return local_eners_dict 
       
               
              
       

