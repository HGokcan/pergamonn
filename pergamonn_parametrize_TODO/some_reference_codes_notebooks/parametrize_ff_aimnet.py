import os
import sys
import yaml

import numpy as np
import copy
import torch

from conformer_generator_aimnet import conformer_generator
from fit_to_aimnet import fit2aimnet
from get_dict_params import get_dict_params
from perform_mm import perform_mm
import matplotlib.pyplot as plt
from build_topology import new_topology
from util import plot_all
from util import create_dir


class calculation_settings():

    def __init__(self):
    
       self.parentdir=os.getcwd()
       self.degree_step=int(30)
       self.optimize=True
       
       self.fmax=0.001
       self.model='wb97m'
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
       
    def read_config(self,config_file):
         config = yaml.load(open(config_file).read(), Loader=yaml.SafeLoader)
        
         if('insdf' not in config.keys()):
            print("ERROR: Provide an sdf file with insdf keyword")
            sys.exit(-1)

         if('parentdir' in config.keys()): self.parentdir=config['parentdir'] 
         else:   self.parentdir=os.getcwd()
         
         self.insdf=os.path.join(self.parentdir,str(config['insdf']))
         
         if('degree_step' in config.keys()): self.degree_step=int(float(config['degree_step']))         
         if('optimize' in config.keys()): self.optimize=config['optimize']    
         
         if('fmax' in config.keys()): self.fmax=float(config['fmax'])         
         if('model' in config.keys()): self.model=config['model']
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
             

    
class parametrize:

    def __init__(self,settings):

       self.parentdir=settings.parentdir 
       self.insdf=settings.insdf

       self.degree_step=settings.degree_step
       self.optimize=settings.optimize
       self.plot=settings.plot
       
       self.fmax=float(settings.fmax)
       self.model=settings.model
       self.isensemble=settings.isensemble
       self.model_no=settings.model_no #0,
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

       self.fit_results_dir=os.path.join(self.savedir,"fit_results")
       if (not os.path.exists(self.fit_results_dir)): os.mkdir(self.fit_results_dir)
          
    def get_ener_values(self,outs):
    
        self.aim_energies=np.array(outs[0][2])
        self.Emm=np.array(outs[0][3])
        self.degrees=outs[0][4]
        self.tor_ids=outs[0][5]
        self.ofiles=outs[0][6]  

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

        self.Erel_aimnet=np.array(Erel_aimnet)
        self.Erel_mm=np.array(Erel_mm)

        self.dict_params_list=None
        self.registered_ff_list=None
        self.torsion_list=None
        
        
         
    def generate_conformers(self):       

       generator=conformer_generator(self.insdf,
                                     degree_step=self.degree_step,
                                     optimize=self.optimize,
                                     fmax=self.fmax,
                                     model=self.model,
                                     isensemble=self.isensemble,
                                     model_no=self.model_no,
                                     is_qbc=self.is_qbc,
                                     mm_ff=self.mm_ff,
                                     mm_opt_tol=self.mm_opt_tol,
                                     savedir=self.savedir)
                              

       outs,self.small_ff_options,self.registered_ff,self.same_torsions=generator.run()
       
       if(self.optimize):
          self.get_ener_values(outs)
       

    def fit_mm2aim(self):
    
        dict_params_list=[]
        registered_ff_list=[]
        torsion_list=[]

        for i in range(0,self.Emm.shape[0],1):

            emm2fit=[float(e) for e in self.Erel_mm[i]]
            eaim2fit=[float(e) for e in self.Erel_aimnet[i]]
            dih2fit=[float(d) for d in self.degrees[i]]
            tid2fit=[t for t in self.tor_ids[i]][0].split('_')
            
            tid=str(','.join(tid2fit))
            figname=self.insdf.split('/')[-1].split('.')[0]+str('_'.join(tid2fit))
            figtitle=os.path.join(self.fit_results_dir,figname)

            if(tid2fit not in torsion_list): torsion_list.append(tid2fit)
    
            paramout=figtitle
            
            fitter=fit2aimnet(self.savedir,paramout,
                              eaim2fit,
                              dih2fit,
                              emm2fit)  
                               
            multiplicity,phase_offset,fitted_coefficients,min_err_id=fitter.run()

            min_nfunctions=self.nfunctions
            if(int(self.nfunctions)!=int(min_err_id)):
               print('nfuctions is requested as %d'%(int(self.nfunctions)))
               print('but nfunctions=%s gives min RMSE.'%(int(min_err_id)))
               print('Replacing nfunctions with %d'%(int(min_err_id)))
               min_nfunctions=int(min_err_id)
            
            
            getparam=get_dict_params(fitted_coefficients,
                                     phase_offset,
                                     multiplicity,
                                     dih2fit,
                                     emm2fit,
                                     nfunctions=min_nfunctions)

            dict_params,enervals=getparam.run()
            dict_params_list.append(dict_params)
    

            infiles=self.ofiles[i]
            reg_ff=list(np.array(self.registered_ff[i]).flatten())
            registered_ff_list.append(reg_ff[0])

            mm_minimizer=perform_mm(molfiles=infiles,
                                    moldir=self.savedir,
                                    force_field=self.mm_ff,
                                    dihedral_potE=self.dihedral_potE,
                                    force_const=self.force_const,
                                    opt_tol=self.mm_opt_tol,
                                    outdir=self.savedir,
                                    small_ff_options=self.small_ff_options,
                                    registered_ff=reg_ff,
                                    dict_params=dict_params)


            mmener_kcal_fit,mm_torsions_fit,mm_pos_fit=mm_minimizer.run()

            mmener_fit=[(float(str(e).split(' ')[0])*0.239006)/627.51 for e in np.array(mmener_kcal_fit)]
            Erel_mm_fit=[]
            for i,ener in enumerate(mmener_fit):
                enermm=ener
                mine_mm=min(mmener_fit)
                rel_mm=(enermm-mine_mm)*627.51
                Erel_mm_fit.append(rel_mm)

            Erel_mm_fit=np.array(Erel_mm_fit)
            if(settings.plot):
               plot_all(dih2fit,eaim2fit,emm2fit,enervals,Erel_mm_fit,tid,figtitle)


            #move file
            for f in infiles:
              fname=f.split("/")[-1].split(".sdf")[0]
              tordest=fname.split("dih_")[-1].split("_deg")[0]
              tordir=os.path.join(self.savedir,tordest)

              srcf=os.path.join(self.savedir,fname+".sdf")
              destf=os.path.join(tordir,fname+".sdf")
              os.rename(srcf,destf)

              srcf=os.path.join(self.savedir,fname+"_mm_fit.pdb")
              destf=os.path.join(tordir,fname+"_mm_fit.pdb")
              os.rename(srcf,destf)
                        
            print('%s'%("#"*60))
            
                        
        self.dict_params_list=dict_params_list
        self.registered_ff_list=registered_ff_list
        self.torsion_list=torsion_list
        
        
    def build_top_crd(self): 
          
       top_builder=new_topology(self.insdf,
                                self.savedir,
                                self.dict_params_list,
                                self.torsion_list,
                                self.registered_ff_list[0],
                                self.same_torsions[0])
                                
       top_builder.generate()   
       
       
    def run(self): 
        
        #generate conformers and minimize them with aimnet and MM
        self.generate_conformers()
        print("%s"%("#"*80))
        print("%s"%("#"*80))
        print("%s"%("#"*80))
        print("\n")
        #perform fitting
        self.fit_mm2aim()

        #build topology and crd files
        self.build_top_crd()
        
        
        
if __name__ == "__main__":

   settings=calculation_settings()
   
   if(len(sys.argv)>1):
     opt_cfg= sys.argv[1]
     settings.read_config(opt_cfg)
                      
   else:
     print("@ ERROR: Please provide config file.")
     sys.exit(-1)
    
   create_dir(settings.savedir)  
   
   parametrizer=parametrize(settings)
   parametrizer.run()
   
   
             
        
           
       
