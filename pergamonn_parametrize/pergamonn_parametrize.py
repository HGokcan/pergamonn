import os
import sys
import yaml
import shutil
import numpy as np
import copy
import torch
import matplotlib.pyplot as plt
import json
import io

from pergamonn_parametrize.conformer_generator_aimnet import conformer_generator
from pergamonn_parametrize.fit_to_aimnet import fit2aimnet
from pergamonn_parametrize.get_dict_params import get_dict_params
from pergamonn_parametrize.perform_param_mm import get_mm_ener
from pergamonn_parametrize.build_topology import new_topology
from pergamonn_parametrize.param_utils import plot_all
from pergamonn_parametrize.param_utils import create_dir

from aimnet_models.get_calculators import get_calculator
from pergamonn import pergamonn_header

def print_header(config_dict):

    print("""
┌─┐┌─┐┬─┐┌─┐┌┬┐┌─┐┌┬┐┬─┐┬┌─┐┌─┐
├─┘├─┤├┬┘├─┤│││├┤  │ ├┬┘│┌─┘├┤ 
┴  ┴ ┴┴└─┴ ┴┴ ┴└─┘ ┴ ┴└─┴└─┘└─┘
    """, file=sys.stdout , flush=True) 
    print("Acknowledgments: ", file=sys.stdout , flush=True)
    print("  This tool is based on ParametrizANI by Pablo R. Arantes", file=sys.stdout , flush=True)
    print("  (github.com/pablo-arantes/ParametrizANI).", file=sys.stdout , flush=True)
        
    print('---------------------------------------------------------------------------------', file=sys.stdout , flush=True)    
    print("\n\n", file=sys.stdout , flush=True)
    for key,val in config_dict.items():
        print('%-30s : %-50s'%(str(key),str(val)), file=sys.stdout , flush=True)
    print('\n', file=sys.stdout , flush=True)    
    print('---------------------------------------------------------------------------------', file=sys.stdout , flush=True)    
    print("\n\n", file=sys.stdout , flush=True)
    
    
class calculation_settings():

    def __init__(self):
    
       self.parentdir=os.getcwd()
       self.degree_step=int(30)
       self.torsion_inputs=None
       self.optimize=True
       
       self.fmax=0.001
       self.model='aimnet'
       self.model_name='wb97m'
       
       self.isensemble=True
       self.model_no=0
       self.is_qbc=False,    
          
       self.mm_ff="gaff-2.11",
       self.mm_opt_tol=0.001,
       self.dihedral_potE="0"
       self.force_const=1000.0  
       self.nfunctions=5
       self.plot=True           
       self.savedir=os.path.join(self.parentdir,'fitting') 
       self.logfile='pergamonn_parametrize.log'
       self.calculator=None
       self.plot=True
       self.json_out='pergamonn_parametrize.json'
       self.final_ener_dict=dict()
       
       self.modelpath=None
       
    def read_config(self,config_file):
         config = yaml.load(open(config_file).read(), Loader=yaml.SafeLoader)
        
         if('insdf' not in config.keys()):
            print("ERROR: Provide an sdf file with insdf keyword",file=sys.stdout , flush=True)
            sys.exit(-1)

         if('parentdir' in config.keys()): self.parentdir=config['parentdir'] 
         else:   self.parentdir=os.getcwd()
         
         self.insdf=os.path.join(self.parentdir,str(config['insdf']))
         
         if('degree_step' in config.keys()): 
             degree_step=config['degree_step']
             if(type(degree_step) != int):
                  degree_step_list=degree_step.split(',')
                  degree_step=[int(float(x)) for x in degree_step_list]   
             self.degree_step=degree_step    
         
         if('torsion' in config.keys()): 
             self.torsion_inputs=list(config['torsion'])
         
                  
         if('optimize' in config.keys()): self.optimize=config['optimize']    
         
         if('fmax' in config.keys()): self.fmax=float(config['fmax'])         
         if('model' in config.keys()): self.model=config['model']
         if('model_name' in config.keys()): self.model_name=config['model_name']
         
         if('isensemble' in config.keys()): self.isensemble=config['isensemble']
         if('model_no' in config.keys()): self.model_no=config['model_no'] 
         if('is_qbc' in config.keys()): self.is_qbc=config['is_qbc']
         
         if('mm_ff' in config.keys()): self.mm_ff=config['mm_ff']
         if('mm_opt_tol' in config.keys()): self.mm_opt_tol=float(config['mm_opt_tol'])
         if('dihedral_potE' in config.keys()): self.dihedral_potE=config['dihedral_potE']
         if('force_const' in config.keys()): self.force_const=float(config['force_const'])
         if('nfunctions' in config.keys()): self.nfunctions=int(float(config['nfunctions']))
         if('plot' in config.keys()): self.plot=float(config['plot'])
         if('savedir' in config.keys()): 
             self.savedir=os.path.join(self.parentdir,config['savedir'])
             
             
         if('logfile' in config.keys()):  self.logfile=config['logfile']
         if('plot' in config.keys()):  self.plot=config['plot']
         
         if('json_out' in config.keys()):  self.json_out=config['json_out']
         
         cdir = os.path.dirname(os.path.abspath(__file__))
         root=os.path.abspath(os.path.join(cdir, os.pardir))
         aimdir=os.path.join(root,'aimnet_models')
         modelfile='aimnet2_'+self.model_name+'-d3_'+str(self.model_no)+'.jpt' #aimnet2_wb97m-d3_0.jpt
         self.modelpath=os.path.join(aimdir,modelfile)
         
class parametrize:

    def __init__(self,settings):

       self.parentdir=settings.parentdir 
       self.insdf=settings.insdf

       self.degree_step=settings.degree_step
       self.torsion_inputs=settings.torsion_inputs
       self.optimize=settings.optimize
       self.plot=settings.plot
       
       self.fmax=float(settings.fmax)
       self.model=settings.model
       self.model_name=settings.model_name
       
       self.isensemble=settings.isensemble
       self.model_no=settings.model_no #0,
       self.calculator=settings.calculator
       self.is_qbc=settings.is_qbc #False,
       
       self.mm_ff=settings.mm_ff #"gaff-2.11",
       self.mm_opt_tol=float(settings.mm_opt_tol) #0.01,
       self.dihedral_potE=str(settings.dihedral_potE)
       self.force_const=float(settings.force_const)
       self.nfunctions=settings.nfunctions       

       self.savedir=settings.savedir
       
       self.aim_energies=None
       self.Emm=None
       self.degrees=None
       self.tor_ids=None
       self.files=None
       self.Erel_aimnet=None
       self.Erel_mm=None
       
       self.small_ff_options=None
       self.registered_ff=None
       self.same_torsions=None
       self.torsion_with_symbols=None
       self.pdbfiles=[]
       

       self.fit_results_dir=os.path.join(self.savedir,"fit_results")
       if (not os.path.exists(self.fit_results_dir)): os.mkdir(self.fit_results_dir)
       
       self.molfiles_dir=os.path.join(self.savedir,"mol_files")
       if (not os.path.exists(self.molfiles_dir)): os.mkdir(self.molfiles_dir)
       self.calculator=settings.calculator
       self.plot=settings.plot
       self.model_name=settings.model_name
       self.json_out=settings.json_out
       self.modelpath=settings.modelpath
       
       self.min_positions=None
       self.min_topologies=None
       self.ener_dict=dict()
          
    def get_ener_values0(self,outs):
    
        #self.aim_energies=np.array(outs[0][2])
        #self.Emm=np.array(outs[0][3])
        #self.degrees=outs[0][4]
        #self.tor_ids=outs[0][5]
        #self.ofiles=outs[0][6]  

        self.aim_energies=[np.array(_o) for _o in outs[0][2]]
        self.Emm=[np.array(_o) for _o in outs[0][3]]
        self.degrees=[np.array(_o) for _o in outs[0][4]]
        self.tor_ids=[np.array(_o) for _o in outs[0][5]]
        self.ofiles=[np.array(_o) for _o in outs[0][6]] 
        
        
        Erel_aimnet=[]
        Erel_mm=[]
        for i,ener in enumerate(self.aim_energies):

            enermm=self.Emm[i]
    
            mine=min(ener)
            mine_mm=min(enermm)
    
            rel=(ener-mine)*627.51
            rel_mm=(enermm-mine_mm)*627.51
    
            Erel_aimnet.append(rel)
            Erel_mm.append(rel_mm)

        '''
        self.Erel_aimnet=np.array(Erel_aimnet)
        self.Erel_mm=np.array(Erel_mm)
        '''
        self.Erel_aimnet=[np.array(erel) for erel in Erel_aimnet]
        self.Erel_mm=[np.array(erel) for erel in Erel_mm]
        
        self.dict_params_list=None
        self.registered_ff_list=None
        self.torsion_list=None
        
    def get_ener_values(self,ener_dict):    
    
        self.Erel_mm=[]
        self.Erel_aimnet=[]
        self.degrees=[]
        self.tor_ids=[]

        for sdf,v1 in ener_dict.items():
            for tor,v2 in v1.items():
                degrees=list(v2.keys())
                Eaimnet=[v2[x]['Eaimnet'] for x in degrees]
                Emm=[v2[x]['Emm'] for x in degrees]   
                
                self.Erel_mm.append(Emm)
                self.Erel_aimnet.append(Eaimnet)
                self.degrees.append(degrees)
                self.tor_ids.append(tor)
          
    def generate_conformers(self):       

       generator=conformer_generator(self.insdf,self.modelpath,
                                     degree_step=self.degree_step,
                                     in_torsion=self.torsion_inputs,
                                     optimize=self.optimize,
                                     fmax=self.fmax,
                                     mm_ff=self.mm_ff,
                                     mm_opt_tol=self.mm_opt_tol,
                                     savedir=self.savedir)

       minpdbs,energies_aim,energies_mm,self.ener_dict,self.registered_ff,pos,top=generator.run()
       
       if(self.optimize):
          #self.get_ener_values(ener_dict)
          self.min_positions=pos
          self.min_topologies=top


    def fit_mm2aim(self):
    
        dict_params_list=[]
        registered_ff_list=[]
        torsion_list=[]
        tordirlist=[]

        json_dict=dict()

        for sdf,v1 in self.ener_dict.items():
            for tor,v2 in v1.items():
                dih2fit=list(v2.keys())
                
                eaim2fit=[v2[x]['Eaimnet'] for x in dih2fit]
                emm2fit=[v2[x]['Emm'] for x in dih2fit]
                tid2fit=tor.split('_')
                print('  Fitting for torsion: [%s,%s,%s,%s]'%(tid2fit[0],tid2fit[1],tid2fit[2],tid2fit[3]), file=sys.stdout , flush=True)

                figname=sdf.split('/')[-1].split('.')[0]+'_'+tor
                figtitle=os.path.join(self.savedir,figname)
                new_fitdir=os.path.join(self.fit_results_dir,tor)
                if(not os.path.exists(new_fitdir)): os.mkdir(new_fitdir)
                paramout=new_fitdir+'/'+tor 


                fitter=fit2aimnet(self.savedir,paramout,
                                  eaim2fit,
                                  [float(d) for d in dih2fit],
                                  emm2fit)  
                              
                multiplicity,phase_offset,fitted_coefficients,min_err_id,fit_curve_dict=fitter.run()
                min_nfunctions=self.nfunctions
                
                
                plot_all([float(d) for d in dih2fit],
                          eaim2fit,
                          emm2fit,
                          fit_curve_dict,
                          tor,
                          figtitle,
                          self.mm_ff)

        
                
    def build_top_crd(self): 
          
       top_builder=new_topology(self.insdf,
                                self.pdbfiles,
                                self.savedir,
                                self.dict_params_list,
                                self.torsion_list,
                                self.registered_ff_list[0])#,
                                #self.same_torsions[0])
                                
       top_builder.generate()   
       
       
    def run(self): 
        
        #generate conformers and minimize them with aimnet and MM
        print('GENERATING CONFORMERS AND MINIMIZING\n', file=sys.stdout , flush=True)
        self.generate_conformers()
        
       
        print('\n', file=sys.stdout , flush=True)
        print('%s\n'%("*"*80), file=sys.stdout , flush=True)

        print('FITTING MM TO AIMNET\n', file=sys.stdout , flush=True)
        #perform fitting
        self.fit_mm2aim()

        print('\n', file=sys.stdout , flush=True)
        print('%s\n'%("*"*80), file=sys.stdout , flush=True)
        
        """
        try:
           to_unicode = unicode
        except NameError:
           to_unicode = str    
        
        json_out=os.path.join(self.savedir,self.json_out)

        if not os.path.isfile(json_out):
          jsondict=final_dict
        else:     
          with open(json_out) as injson:
              jsondict = json.load(injson)
              jsondict.update(final_dict)
      
        with io.open(json_out, 'w', encoding='utf8') as outfile:
          str_ = json.dumps(jsondict,
                            indent=4, 
                            sort_keys=False,
                            separators=(',', ': '), 
                            ensure_ascii=False)
                          
          outfile.write(to_unicode(str_))
        
        
    
        #build topology and crd files
        #I have problem in frcmod generation
        #self.build_top_crd()
        
        """
                
class parametrizer:

  def __init__(self,config=None, 
                    config_dict=None,
                    logfile=None):
                   
      self.config=config
      self.config_dict=config_dict
      self.settings=None
      self.logfile=logfile
      self.model_names=None
      self.write_header=True
      self.model_file_names=None
      
  def run(self):
  
      if(self.config is None and self.config_dict is None):
         print('Error: there is no settings file is provided with --config', file=sys.stdout , flush=True)
         sys.exit(-1)

      if(self.config is not None):
         self.settings=calculation_settings() 
         self.settings.read_config(self.config)    

      if(self.settings.logfile is not None):
         old_stdout = sys.stdout
         log_file = open(self.settings.logfile,"w")
         sys.stdout = log_file
               
      
      pergamonn_header()
      
      print_config=dict()
      
      print_config['Input directory']=self.settings.parentdir.split('/')[-1] #[self.settings.parentdir.split('/')[-1] ] 
      print_config['Output directory']=self.settings.savedir.split('/')[-1] #[f.split('/')[-1] for f in self.settings.savedir] 
      print_config['Input file']=self.settings.insdf.split('/')[-1] #[f.split('/')[-1] for f in self.settings.insdf]           
      print_config['Model']=self.settings.model.split('/')[-1]
        
      print_config['Model name']=self.settings.model_name
      print_config['MM force field']=self.settings.mm_ff  
      print_config['Torsions']=self.settings.torsion_inputs          
      print_config['Degree steps']=self.settings.degree_step
      print_config['Optimize']=self.settings.optimize
      print_config['Model fmax']=self.settings.fmax
      print_config['MM fmax']=self.settings.mm_opt_tol
      print_config['MM force constant']=self.settings.force_const
      print_config['Nfunctions']=self.settings.nfunctions
      print_config['Ensemble']=self.settings.isensemble
      print_config['QBC']=self.settings.is_qbc 
      
      calc_config=dict()
      calc_config['is_NB']=False          
      calc_config['egas']=True           
      calc_config['isensemble']=self.settings.isensemble
      calc_config['is_qbc']=self.settings.is_qbc 
      
      self.model_names=[self.settings.model_name]
 
                  
      print_header(print_config)
      
     
      create_dir(self.settings.savedir)  
      paramit=parametrize(self.settings)
      paramit.run()
      
      
      if(self.settings.logfile is not None):
         sys.stdout = old_stdout
         log_file.close()        
      
      if os.path.exists(self.settings.logfile):
         srcf=self.settings.logfile
         dest=self.settings.savedir+"/"+srcf.split('/')[-1]
         shutil.move(srcf, dest)  
 
   
        
           
       
