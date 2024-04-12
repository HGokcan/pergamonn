import os
import sys
import glob
import pickle
import json
import io
import yaml
import shutil

import warnings
warnings.filterwarnings("ignore")
from pergamonn_binding.calculation_settings import calculation_settings
from pergamonn import pergamonn_header

class pergamonn_binding_ener:

  def __init__(self,config=None,logfile=None):
                   
      self.config=config
      self.settings=None
      self.logfile=logfile

  def read_config(self):
      '''
      ############################################################
      READ YAML FILE FOR CONFIG
      ############################################################
      '''  
      if(self.config is None):
         print('Error: there is no settings file is provided with --config', file=sys.stdout , flush=True)
         sys.exit(-1)
         
      self.settings=calculation_settings()
      self.settings.read_config(self.config)
      if(self.logfile is not None):
         self.settings.logger_f=self.logfile
      
  def run(self):
  
      if(self.config is None):
         print('Error: there is no settings file is provided with --config', file=sys.stdout , flush=True)
         sys.exit(-1)

      self.settings=calculation_settings() 
      self.settings.read_config(self.config)
      
      if(self.settings.logger_f is not None):
         old_stdout = sys.stdout
         log_file = open(self.settings.logger_f,"w")
         sys.stdout = log_file
      
      pergamonn_header()
      
      #for f in self.settings.ligfiles: print(f)
      #for f in self.settings.pdbfiles: print(f)  
                  
      '''
      ###################################################################################     
      NOW WE CAN START CALCULATIONS
      ###################################################################################     
      '''

         
      ###################################################################################   
      if(self.settings.calc=='binding'):
         '''
         ############################################################
         COMPUTE BINDING ENERGY BETWEEN PROTEIN (PDB) AND 
         LIGANDS (SDF)
         ############################################################
         '''   
         
         from pergamonn_binding.calc_binding_ener import calc_binding_ener
         binding_calculator=calc_binding_ener(self.settings)
         binding_calculator.run()
         
      ############################################################

      
      ############################################################
      if(self.settings.logger_f is not None):
         sys.stdout = old_stdout
         log_file.close() 

         srcf=self.settings.logger_f
         dest=self.settings.savedir+"/"+srcf.split('/')[-1]
         shutil.move(srcf, dest) 
               
      #copy input yaml file inside save directory as run_settings
      #destf=os.path.join(self.settings.savedir,'run_self.settings.yaml') 
      #shutil.copy2(opt_cfg,destf)
      
      

   

