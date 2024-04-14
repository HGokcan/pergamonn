import torch
import sys,os
import shutil
import numpy as np
import argparse
import json
import io
import sys

from rdkit import Chem
from openbabel import pybel

import warnings
warnings.filterwarnings("ignore")

##################################################################
#from compute_strain_energy.bound_conformer_min import perform_restrained_minimization
#from compute_strain_energy.global_conformer_min import global_min_finder
#from compute_strain_energy.strain_settings import strain_settings
#from compute_strain_energy.conformer_generator import generate_conformers
#from compute_strain_energy.mol_properties_generator import mol_props_generator

from pergamonn_opt_tools.restrained_min_performer import perform_restrained_minimization
from pergamonn_opt_tools.global_min_finder import global_min_finder

from pergamonn_strain.strain_settings import strain_settings
from pergamonn_strain.conformer_generator import generate_conformers

from pergamonn_utilities.mol_properties_generator import mol_props_generator

from pergamonn import pergamonn_header

##################################################################

def print_header():
    print("""
┬  ┬┌─┐┌─┐┌┐┌┌┬┐  ┌─┐┌┬┐┬─┐┌─┐┬┌┐┌
│  ││ ┬├─┤│││ ││  └─┐ │ ├┬┘├─┤││││
┴─┘┴└─┘┴ ┴┘└┘─┴┘  └─┘ ┴ ┴└─┴ ┴┴┘└┘
    """, file=sys.stdout , flush=True) 
    print('---------------------------------------------------------------------------------', file=sys.stdout , flush=True)  
    '''  
    print("\n\n")
    for key,val in config_dict.items():
        print('%-30s : %-50s'%(str(key),str(val)))
    print('\n')    
    print('---------------------------------------------------------------------------------')  
    '''  
    print("\n\n", file=sys.stdout , flush=True)
    
   
class compute_ligand_strain():

    def __init__(self, config=None,calculator=None):
    
       self.config=config    
       self.hartree2kcal=627.51
       self.bound_dict=dict()
       self.global_min_dict=dict()
       self.calculator=calculator
       self.restrain_inchi=None
       self.restrain_mols=None
       self.invalid_mols=None

    def print_config(self,indict,name,
                     indent=False,
                     last=False,
                     exclude=True):
                     
        if(not indent): 
           indt=''
           #print("%-s"%('-'*60))
           print("\n", file=sys.stdout , flush=True)
        else: 
           indt='   '
         
        exclude_list=['in_sdf','nnp','calculator'] 
        print("%-s"%(indt+name), file=sys.stdout , flush=True)
        for key,val in indict.items():
            val2=str(val).split('/')[-1]
            if(exclude):
               
               if(key not in exclude_list): print("%-20s : %-s"%(indt+key,val2), file=sys.stdout , flush=True)
            else: print("%-20s : %-s"%(indt+key,val2), file=sys.stdout , flush=True)
            
        if(last):
            print("%s\n"%('-'*60), file=sys.stdout , flush=True)
            #print("\n")
            
            
            
    def list_duplicates_idx(self,seq,item):
        """
        # FIND INDICES OF DUPLICATES IN A LIST
        """
        start_at = -1
        locs = []
        while True:
            try:
                loc = seq.index(item,start_at+1)
            except ValueError:
                break
            else:
                locs.append(loc)
                start_at = loc
        return locs  
           
    def bound_computer(self,restrain_config):
        """
        # PERFORM RESTRAINED MINIMIZATION FOR BOUND CONFORMATION
        #    we will loop over ligands and perform restrained minimization
        #    this is mainly because we do not yet have a batch optimizer
        #    that can apply torsional constrains
        """    
        restrain_min=perform_restrained_minimization(in_config=restrain_config)
        self.bound_dict,self.restrain_mols,self.invalid_mols=restrain_min.run() #to get inchikey=self.bound_dict[ligid]['inchikey']

        if(len(self.restrain_mols)!=0):
           self.restrain_inchi=[Chem.inchi.MolToInchiKey(mol) for mol in self.restrain_mols]
           no_error=True
        else:        
           no_error=False
           
        return no_error   
        
    def get_duplicates(self,conformer_config):
        """
        # LOOK FOR DUPLICATES
        #    make sure to see if there are duplicates using inchikey
        #    if so perform conformer generation and global minimization
        #    only for one of them.
        #    while going through the dictionaries use these indices and inchikeys
        #    to match molecules
        """
        suppl=Chem.SDMolSupplier(conformer_config['in_sdf'],removeHs=False)
        inmols = [x for x in suppl if x is not None]   
        #print('self.invalid_mols',self.invalid_mols)
        #perform this only for valid molecules
        if(self.invalid_mols is not None):
           rdkitmols=[m for m in inmols if m.GetProp('_Name') not in self.invalid_mols]
        else:  rdkitmols=inmols  
        
        #print(len(inmols),len(self.invalid_mols),len(rdkitmols))
           
        for mol in rdkitmols: mol.SetProp('inchikey',Chem.inchi.MolToInchiKey(mol))
        
        inchikeys=[Chem.inchi.MolToInchiKey(mol) for mol in rdkitmols if mol is not None]
        
        loclist=[self.list_duplicates_idx(inchikeys,ikey) for ikey in inchikeys]
        
        duplicate_idx=[list(x) for x in set(tuple(x) for x in loclist)] #duplicate pairs
        global_idx_list=sorted([u[0] for u in duplicate_idx]) #select only 1 for each duplicate pairs
        
        global_inchikeys=[inchikeys[i] for i in global_idx_list]
        mols_for_global=[rdkitmols[i] for i in global_idx_list] 
        
        #assign global pair to restrained mol
        for i,rmol in enumerate(self.restrain_mols):
           if(self.restrain_inchi[i] in global_inchikeys):
              idx=global_inchikeys.index(self.restrain_inchi[i])
              gmol=mols_for_global[idx]
              gmol_name=gmol.GetProp('_Name')
              rmol.SetProp('global_pair',gmol_name)
              rmol_name=rmol.GetProp('_Name')
              self.bound_dict[rmol_name]['global_pair']=gmol_name
              
        #for mol in mols_for_global: mol.SetProp('inchikey',Chem.inchi.MolToInchiKey(mol))
        
        return mols_for_global

    def get_conformers(self,mols_for_global,conformer_config):

        """    
        # GENERATE CONFORMERS(FOR NOW ONLY OMEGA) AND GET MOLECULAR PROPERTIES(RDKIT)
        #    the molecules will have inchikey in the sdf 
        #    in here if input sdf has more than 1 molecule in it
        #    so we loop over every molecule in the sdf file
        #    and generate conformers iteratively
        """
        
        conformer_sdf_files=[]
        self.mol_prop_dict=dict()
        #if(self.invalid_mols is not None): 
        for mol in mols_for_global:
            if mol is not None :
                ligid=mol.GetProp('_Name')  
                
                #generate conformers for ligands 
                #that have valid restrained minimization
                
                if(ligid not in self.invalid_mols):
                   ikey=mol.GetProp('inchikey')
                 
                   newsdf=conformer_config['workdir']+'/'+ligid+".sdf"
                  
                   sdffile=open(newsdf,'w')
                   rdwriter = Chem.SDWriter(sdffile) 
                   rdwriter.write(mol)
                   rdwriter.flush()
                   rdwriter.close() 
                   sdffile.close() 
                            
                   conformer_config['moltitle']=ligid  
                   conformer_config['in_sdf']=newsdf

                   generator=generate_conformers(conformer_config)
                   conformer_sdf,omega_out=generator.run()
                   
                   if(omega_out):
                      finmols = list(pybel.readfile('sdf', conformer_sdf))
                      if(len(finmols)!=0):
                         conformer_sdf_files.append(conformer_sdf)
      
                         #mol property generator, 
                         prop_generator=mol_props_generator(conformer_sdf)
                         mol_props,ligid=prop_generator.run()
                     
                         self.mol_prop_dict[ikey]=mol_props 
                      else:
                         print('Error reading conformers for %s ...'%(ligid),file=sys.stdout , flush=True)   
                    
                   os.remove(newsdf) 


        return  conformer_sdf_files
        
    def global_computer(self,conformer_sdf_files,batch_config):

        """
        # FIND GLOBAL MINIMA WITH BATCH OPTIMIZER
        #    since we have multiple ligands with 
        #    separate sdf files containing their conformers
        #    we loop over them and find global minima iteratively for each ligand
        """
        if(not os.path.exists(batch_config['global_dir'])): 
            os.mkdir(batch_config['global_dir']) 
 
        for f in conformer_sdf_files:
            #print("PERFORMING GLOBAL MINIMIZAITON FOR")
            print("        Ligand : %s\n"%(f.split('/')[-1]), file=sys.stdout , flush=True)
            
            glob_finder=global_min_finder(f,in_config=batch_config,is_global=True)
            current_dict,ligname,global_ikey=glob_finder.run()
            ##self.global_min_dict[ligname]=current_dict            
            #match dictionary elements for duplicates & uniques  
            #keys are ligand ids      
            for key in self.bound_dict.keys():
                bound_ikey=self.bound_dict[key]['inchikey']
                if(bound_ikey==global_ikey):  
                    self.global_min_dict[key]=current_dict  
            print("%s\n"%('-'*100), file=sys.stdout , flush=True)
            
    def join_dicts(self):
    
        """    
        # COMBINE ALL DICTIONARIES INTO ONE 
        """
        strain_dict=dict()

        for blig,bound_vals in self.bound_dict.items():
        
            current_dict=dict()
            
            #we do not want additional info at the beginning, 
            #so 1st we will skip the following and add them at the end
            skip_dict=dict()
            skip_keys=['constrained_dih','constrained_dih_values','constrain_epsilon']
            
            #get bound calculation values
            for key,vals in bound_vals.items():
                if(key not in skip_keys):
                   if(key!='inchikey'):
                      current_dict[key]=vals
                      if(key=='global_pair'):
                         glob_pair=current_dict[key]
                         
                else:
                   if(key!='inchikey'):
                      skip_dict[key]=vals   
      
            #get global calculation values
            #only if they exist
            if(glob_pair in self.global_min_dict.keys()):
               for key,vals in self.global_min_dict[glob_pair].items():
                   if(key!='inchikey'):
                       current_dict[key]=vals            

                         
               #compute strain energy
               if(current_dict['constrained_min_success'] and 
                  current_dict['global_min_success']):
               
                  ebound=float(current_dict['bound_energy_hartree'])
                  eglob=float(current_dict['global_energy_hartree'])
                  estrain=ebound-eglob
                  estrain_kcal=estrain*self.hartree2kcal
                  current_dict['strain_energy']=estrain
                  current_dict['strain_energy_kcal']=estrain_kcal          
                 
               #get molecular property values
               ikey=self.bound_dict[blig]['inchikey']
               for key,vals in self.mol_prop_dict[ikey].items():
                   current_dict[key]=vals
             
               #now add skip_key values
               for key,vals in skip_dict.items():
                   current_dict[key]=vals    
                
                
               strain_dict[blig]=current_dict   
            
            
        return strain_dict
                                                        
    def run(self,infile=None):

        if(self.config is None):
           print('Error: there is no settings file is provided with --config', file=sys.stdout , flush=True)
           sys.exit(-1)
        
        
          
        """
        #get configuration dictionaries
        """
        settings = strain_settings(in_config=self.config,
                                   calculator=self.calculator,
                                   insdf=infile)
        
        configs=settings.read()
        
        run_config=configs[0]
        restrain_config=configs[1]
        conformer_config=configs[2]
        batch_config=configs[3]


        
        if(settings.logger_f is not None):
           old_stdout = sys.stdout
           log_file = open(settings.logger_f,"w")
           sys.stdout = log_file

        pergamonn_header()
        print_header() 
        
        """
        # PRINT OUT SETTINGS
        """
        #print('LIGAND STRAIN CALCULATION')
        #print('%s\n'%('='*100))
         
        prname="Settings:"
        self.print_config(run_config,prname,indent=False,last=False,exclude=False)
        prname="Restrain minimization config for bound conformation:"
        self.print_config(restrain_config,prname,indent=False)
        prname="Conformer generation config:"
        self.print_config(conformer_config,prname,indent=False)
        prname="Batch minimization config for global conformation:"
        self.print_config(batch_config,prname,indent=False,last=True)
             
                                             
        """
        # 1. PERFORM RESTRAINED MINIMIZATION FOR BOUND CONFORMATION
        """    
        print("STEP 1. PERFORMING MINIMIZATION WITH TORSIONAL RESTRAINS FOR", file=sys.stdout , flush=True)
        print("        %s\n"%(restrain_config['in_sdf'].split('/')[-1]), file=sys.stdout , flush=True)    
        restrain_config['workdir']=settings.workdir 
        no_error=self.bound_computer(restrain_config)
        if(len(self.invalid_mols)!=0 and no_error) : 
           invalid_f=restrain_config['in_sdf'].split('/')[-1].split('.')[-1]+'_invalid_results.sdf'
           print("        %s : %s \n"%('Failed minimization (invalid molecules)',invalid_f), file=sys.stdout , flush=True)
           print("        %s \n"%('Will be performing strain energy calculation only for the valid molecules'), file=sys.stdout , flush=True)

        #check just in case if we have no valid molecules:
        if(self.restrain_mols is None or not no_error):
           print("ERROR IN PERFORMING RESTRAINED MINIMIZATION.", file=sys.stdout , flush=True)
           print("CANNOT PERFORM STRAIN ENERGY CALCULATION\n", file=sys.stdout , flush=True)

           return None, None, None
           
        elif(self.restrain_mols is not None or not no_error):
           if(len(self.restrain_mols)==0):
               print("THERE IS NO MOLECULE THAT ARE VALID AFTER RESTRAINED MINIMIZATION", file=sys.stdout , flush=True)
               print("CANNOT PERFORM STRAIN ENERGY CALCULATION\n", file=sys.stdout , flush=True)
               return None, None, None
               
           else:
               print("\n",file=sys.stdout , flush=True)        
               """
               # 2. LOOK FOR DUPLICATES
               """    
               print("STEP 2. LOOK FOR DUPLICATES", file=sys.stdout , flush=True)
               conformer_config['workdir']=settings.workdir
               mols_for_global=self.get_duplicates(conformer_config)           

               """    
               # 3. GENERATE CONFORMERS(FOR NOW ONLY OMEGA) AND
               #    GET MOLECULAR PROPERTIES(RDKIT)
               """
               print("\n",file=sys.stdout , flush=True) 
               print("STEP 3. GENERATIN CONFORMERS AND GETTING MOLECULAR PROPERTIES", file=sys.stdout , flush=True)
               conformer_sdf_files=self.get_conformers(mols_for_global,conformer_config) 

         
               """
               # 4. FIND GLOBAL MINIMA WITH BATCH OPTIMIZER
               """
               print("\n",file=sys.stdout , flush=True) 
               print("STEP 4. FINDING GLOBAL MINIMA FOR EACH LIGAND", file=sys.stdout , flush=True)
               batch_config['workdir']=settings.workdir
               self.global_computer(conformer_sdf_files,batch_config)
                      
               """    
               # 5. COMBINE ALL DICTIONARIES INTO ONE AND WRITE OUT JSON
               """
               print("\n",file=sys.stdout , flush=True) 
               print("STEP 5. COMBINING ALL DICTIONARIES INTO ONE AND WRITE OUT JSON", file=sys.stdout , flush=True)
               #print(len(self.bound_dict.keys()))
               strain_dict=self.join_dicts()
 


               """    
               # 6. WRITE OUT JSON or RETURN DICT
               #    if jsonfile exists, read and update dictionary
               """  
               if(settings.write_json):
                  try:
                      to_unicode = unicode
                  except NameError:
                      to_unicode = str    
                     
                  if not os.path.isfile(run_config['jsonfile']):
                      jsondict=strain_dict
                  else:     
                      with open(run_config['jsonfile']) as injson:
                          jsondict = json.load(injson)
                          jsondict.update(strain_dict)
      
                  with io.open(run_config['jsonfile'], 'w', encoding='utf8') as outfile:
                      str_ = json.dumps(jsondict,
                                          indent=4, 
                                          sort_keys=False,
                                          separators=(',', ': '), 
                                          ensure_ascii=False)
                      outfile.write(to_unicode(str_))

        

               """    
               # 7. clean etc
               """          
               #clean up     
           
               if settings.clean_all:
                   folders=[restrain_config['bound_dir'],conformer_config['confdir'],batch_config['global_dir']]
                   for dest in folders:
                      shutil.rmtree(dest, ignore_errors=True)                
               else:
                  folders=[restrain_config['bound_dir'],conformer_config['confdir'],batch_config['global_dir'],
                           settings.logger_f,run_config['jsonfile']]
                    
                  if(settings.clean_conf):      
                      shutil.rmtree(conformer_config['confdir'], ignore_errors=True)
                      folders=[restrain_config['bound_dir'],batch_config['global_dir'],
                               settings.logger_f,run_config['jsonfile']]
            
                  result_dir=run_config['in_sdf'].split('.')[0]+"_strain"
           
                  if(not os.path.exists(result_dir)): os.mkdir(result_dir)  
                  for srcf in folders:
                      if(srcf is not None): 
                         dest=result_dir+"/"+srcf.split('/')[-1]
                         shutil.move(srcf, dest) 
                         if(srcf==restrain_config['bound_dir']):
                            bound_directory=dest
                                  
               print('=================================================================================\n', file=sys.stdout , flush=True)
        
        return strain_dict, bound_directory, batch_config
           
         
            
            
            
            

