import os,sys
import numpy as np
import torch

from rdkit import Chem
#from compute_strain_energy.batchopt import optimizing
from pergamonn_opt_tools.batchopt import optimizing
#from compute_strain_energy.get_unique_conformers import get_valid_mols
from pergamonn_utilities.get_unique_conformers import get_valid_mols

class global_min_finder():
    def __init__(self, in_sdf,in_config=None,is_global=True):
    
       self.config=in_config
       self.in_sdf=in_sdf
       self.is_global=is_global
       
       hartree2ev = 27.211386245988
       self.ev2Eh=1/hartree2ev

    def check_validity(self,minconf):
        #there must be a better way but for now
        #since valid mols get rdkit mol but batch optimizer 
        #returns babel mols we write a temporary sdf
        tempf=self.config['global_dir']+'/'+'tmp.sdf'
        with open(tempf, 'w') as f:
            f.write(minconf.write('sdf')) 
            
        suppl=Chem.SDMolSupplier(tempf,removeHs=False)
        minmol = [x for x in suppl]
        mol_filter=get_valid_mols(minmol,multimol=False)

        if(len(mol_filter.run())==1): min_is_valid=True
        else: min_is_valid=False
        if os.path.exists(tempf): os.remove(tempf)  
        
        return min_is_valid
    

    def run(self):
        if(self.in_sdf is None):
           print('PLEASE PROVIDE AND INPUT SDF', file=sys.stdout , flush=True)
           sys.exit(-1)       


        fname=self.in_sdf.split('.')[0].split('/')[-1]
        ligname=fname.split('_conformers')[0] 
        
        
        all_min_sdf=self.config['global_dir']+'/'+fname+"_min.sdf"
        global_min_sdf=self.config['global_dir']+'/'+ligname+"_global_min.sdf"
           
        optimizer = optimizing(self.in_sdf, 
                               self.config["device"], 
                               self.config,
                               is_global=self.is_global)
                               
        optconfs,finished=optimizer.run()   
                
        converged_confs=[x for x in optconfs if float(x.data['fmax'])<=self.config['fmax']]
        
        min_is_valid=False

        if(len(converged_confs)>0):
            Econformers=np.array([float(x.data['E_tot']) for x in converged_confs]) 
            minidx=np.argmin(Econformers)
            #check minimized structure
            min_is_valid=self.check_validity(converged_confs[minidx])
            
            #if it is not valid, loop till find a valid one
            if(not min_is_valid):
               sorted_ener_idx=np.argsort(Econformers)
               new_idx=0
               for i in range(1,len(sorted_ener_idx),1):
                   idx=sorted_ener_idx[i]
                   min_is_valid=self.check_validity(converged_confs[idx])
                   if(min_is_valid):
                      new_idx=idx
                      break
                   
               minidx=new_idx
        
            minconf=converged_confs[minidx]
            
      
        #only enter if no converged conformer, 
        #or even if there is converged, they are not valid
        if(len(converged_confs)==0 or not min_is_valid):    
            Econformers=np.array([float(x.data['E_tot']) for x in optconfs]) 
                
            minidx=np.argmin(Econformers)
            min_is_valid=self.check_validity(optconfs[minidx])
            
            #if it is not valid, loop till find a valid one
            if(not min_is_valid):
               sorted_ener_idx=np.argsort(Econformers)
               new_idx=0
               #print('old minidx',minidx)
               for i in range(1,len(sorted_ener_idx),1):
                   idx=sorted_ener_idx[i]
                   min_is_valid=self.check_validity(optconfs[idx])
                   if(min_is_valid):
                      new_idx=idx
                      break
                   
               minidx=new_idx
       
            minconf=optconfs[minidx]
         
        #min_is_valid=False         
        Emin=minconf.data['E_tot']
        
        min_confid=minconf.data['OE_ID']
        minconf.data['OE_indx']=int(float(min_confid))-1
        
        conf_fmax=minconf.data['fmax']
        converged=minconf.data['Converged']  
         
        #outs=[ligname,minconf,float(Emin),min_confid,float(conf_fmax),converged] 
        if(os.path.exists(all_min_sdf)): os.remove(all_min_sdf)
        for mol in optconfs:
            with open(all_min_sdf, 'a') as f:
               f.write(mol.write('sdf')) 

        if(os.path.exists(global_min_sdf)): os.remove(global_min_sdf)
        with open(global_min_sdf, 'w') as f:
           f.write(minconf.write('sdf')) 
            
        current_dict=dict()
        current_dict['global_final_fmax_eV/A']=float(minconf.data['fmax'])
        current_dict['global_energy_hartree']=float(minconf.data['E_tot'])
        if(float(minconf.data['fmax'])<=self.config['fmax']):
            current_dict['global_min_success']=True
        else:
            current_dict['global_min_success']=False
                                                 
        min_confid=int(float(minconf.data['OE_ID'].split(ligname+'_')[-1]))                                                   
        current_dict['omega_conf_index']=min_confid
        
        current_dict['inchikey']=minconf.data['inchikey']
        
           
        return current_dict,ligname,minconf.data['inchikey']   
   
       
               
              
       

