import os
import sys
import yaml
import glob

from pergamonn_protein_tools.get_prot_in_box import get_prot_in_box
from pergamonn_utilities.utilities import start_box_dict
from pergamonn import pergamonn_header

def print_header(config_dict):
    #calvin S 
    print("""
┌─┐┬─┐┌─┐┌┬┐┌─┐┬┌┐┌  ┌┬┐┌─┐┌─┐┬  ┌─┐
├─┘├┬┘│ │ │ ├┤ ││││   │ │ ││ ││  └─┐
┴  ┴└─└─┘ ┴ └─┘┴┘└┘   ┴ └─┘└─┘┴─┘└─┘                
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
    
       self.pdbdir=None
       self.pdbfiles=None
              
       self.ligdir=None
       self.ligfiles=None

       self.parentdir=''
       self.savedir=None
       self.logger_f=None
              
       self.cutoff_sub_struct=12.0
       self.extract=True
 
       self.box_atoms_dict=None
       self.box_atoms_json=None       
       
       self.sphere=True
       self.hetmol='XXXX'
                           

    def read_config(self,config_file):
    
         
         config = yaml.load(open(config_file).read(), Loader=yaml.SafeLoader)

         if('logfile' in config.keys()): self.logger_f=config['logfile']    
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
                 self.pdbfiles.append(f)
                      
         elif('pdbfile' in config.keys()): 
             if (self.pdbdir is None): self.pdbdir=os.getcwd()
             self.pdbfiles=config['pdbfile'].split(',')
             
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
                 self.ligfiles.append(f)     
                 
         elif('in_sdf' in config.keys()): 
             if (self.ligdir is None): self.ligdir=os.getcwd()
             self.ligfiles=config['in_sdf'].split(',')
         
         else:
             self.ligdir=self.pdbdir
             self.ligfiles=[]
             for f in glob.glob1(self.ligdir,"*.sdf"):
                 self.ligfiles.append(f)                

         #Save Directory     
         if('savedir' in config.keys()): 
             sdir=config['savedir']
             
             if(type(sdir.split('/'))==list):
                #if it is actually full path 
                self.savedir=sdir 
             else: 
                #under parentdir
                self.savedir=os.path.join(self.parentdir,sdir)

         else:
           self.savedir=self.parentdir
           
                 
         if('substruct_cutoff' in config.keys()): self.cutoff_sub_struct=config['substruct_cutoff']
         if('spherical_selection' in config.keys()): self.sphere=config['spherical_selection']  

         if('hetmol' in config.keys()): self.hetmol=config['hetmol']
         
         #This is going to be used for step-wise interaction energy calculations
         if('box_atoms' in config.keys()):
             self.box_atoms_json=config['box_atoms']
             if(os.path.exists(self.box_atoms_json)):
                with open(self.box_atoms_json) as f_in:
                    self.box_atoms_dict=json.load(f_in)


class extract_subprot:

  def __init__(self,config=None):
                   
      self.config=config
      self.settings=None
      
  def run(self):

      if(self.config is None):
         print('Error: there is no settings file is provided with --config', file=sys.stdout , flush=True)
         sys.exit(-1)

      self.settings=calculation_settings() 
      self.settings.read_config(self.config)
          
      '''
      ############################################################
      EXTRACT SUBSTRUCTURES
      ############################################################
      '''   
      if(self.settings.logger_f is not None):
         old_stdout = sys.stdout
         log_file = open(self.settings.logger_f,"w")
         sys.stdout = log_file
      
      pergamonn_header()

      #FOR CPCM NON NB MODEL
      print_config=dict()
      print_config['pdb directory']=self.settings.pdbdir.split('/')[-1]     
      print_config['ligand directory']=self.settings.ligdir.split('/')[-1]      
      print_config['spherical selection']=self.settings.sphere            
      print_config['substructure cutoff']=self.settings.cutoff_sub_struct
      print_header(print_config) 
            
      if not os.path.exists(self.settings.savedir): 
         os.mkdir(self.settings.savedir)
            
      in_fnames=[]
      for f in self.settings.ligfiles:
          ligfile=os.path.join(self.settings.ligdir, f)
       
          #bace_ligands_CAT-13n_min.sdf
          lhead=f.split('.')[0].split("_ligands")[0] #bace
          ltail=f.split('.')[0].split("_ligands")[1] #_CAT-13n_min
      
          pfname=lhead+"_protein"+ltail+".pdb"
          pfile=os.path.join(self.settings.pdbdir, pfname)
          in_fnames.append([pfname,pfile,ligfile])
      
      
      if(self.settings.box_atoms_dict is None):
         self.settings.box_atoms_dict=start_box_dict(in_fnames)
                     
      if(not self.settings.sphere):
         print('\n', file=sys.stdout , flush=True)
         print('WARNING: THE BOX SELECTION METHOD USES THE COORDINATES OF THE LIGAND BOX', file=sys.stdout , flush=True)
         print('         THIS OPTION IS TURNED ON WHEN spherical_selection: False', file=sys.stdout , flush=True) 
         print('         BUT, WE HIGHLY RECOMMEND SPHERICAL SELECTION WITH spherical_selection: True', file=sys.stdout , flush=True)       
         print('         SINCE IT CAPTURES RESIDUES SURROUNDING THE LIGAND BOX MORE APPROPRIATELY...\n', file=sys.stdout , flush=True)
         
                        
      for i,pl in enumerate(in_fnames):
         pname=pl[0].split('_protein')[0]
         protpdb=pl[1]
         ligsdf=pl[2]
         print("\n", file=sys.stdout , flush=True)
         print('Extracting substructure from %30s with cutoff=%.2f'%(protpdb.split('/')[-1],self.settings.cutoff_sub_struct), file=sys.stdout , flush=True)
         
         #Extract substructure
         prot_selector=get_prot_in_box(ligsdf,protpdb,self.settings.cutoff_sub_struct,
                                       box_info_dict=self.settings.box_atoms_dict,
                                       is_sphere=self.settings.sphere,
                                       extract=self.settings.extract,
                                       keep_het=self.settings.hetmol)  
                                                                    
         newprotpdb,het_in_box=prot_selector.prot_in_box()
         
         #move files
         protname=protpdb.split('/')[-1]
         destpdb=os.path.join(self.settings.savedir, protname)
         os.rename(newprotpdb,destpdb)


      if(self.settings.logger_f is not None):
         sys.stdout = old_stdout
         log_file.close() 
         
