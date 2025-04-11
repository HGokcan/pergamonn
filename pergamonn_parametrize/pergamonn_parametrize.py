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
from pergamonn_parametrize.perform_param_mm import perform_mm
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
          
    def get_ener_values(self,outs):
    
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
        
        
         
    def generate_conformers(self):       

       generator=conformer_generator(self.insdf,
                                     degree_step=self.degree_step,
                                     in_torsion=self.torsion_inputs,
                                     optimize=self.optimize,
                                     fmax=self.fmax,
                                     model=self.model,
                                     calculator=self.calculator,
                                     isensemble=self.isensemble,
                                     model_no=self.model_no,
                                     is_qbc=self.is_qbc,
                                     mm_ff=self.mm_ff,
                                     mm_opt_tol=self.mm_opt_tol,
                                     savedir=self.savedir)
                              
       outs,self.small_ff_options,self.registered_ff,self.torsion_with_symbols,self.pdbfiles=generator.run()
       
       if(self.optimize):
          self.get_ener_values(outs)


    def fit_mm2aim(self):
    
        dict_params_list=[]
        registered_ff_list=[]
        torsion_list=[]
        tordirlist=[]

        json_dict=dict()
        #for i in range(0,self.Emm.shape[0],1):
        for i in range(0,len(self.Emm),1):
        
            emm2fit=[float(e) for e in self.Erel_mm[i]]
            eaim2fit=[float(e) for e in self.Erel_aimnet[i]]
            dih2fit=[float(d) for d in self.degrees[i]]
            tid2fit=[t for t in self.tor_ids[i]][0].split('_')
            
            tid=str(','.join(tid2fit))

            newtordir=str('_'.join(tid2fit))
            print('  Fitting for torsion: [%s,%s,%s,%s]'%(tid2fit[0],tid2fit[1],tid2fit[2],tid2fit[3]), file=sys.stdout , flush=True)
            
            if(newtordir not in tordirlist): tordirlist.append(newtordir)
            
            
            figname=self.insdf.split('/')[-1].split('.')[0]+'_'+str('_'.join(tid2fit))
            
            figtitle=os.path.join(self.savedir,figname)

            if(tid2fit not in torsion_list): torsion_list.append(tid2fit)
    
            new_fitdir=os.path.join(self.fit_results_dir,str('_'.join(tid2fit)))
            if(not os.path.exists(new_fitdir)): os.mkdir(new_fitdir)
            
            
            paramout=new_fitdir+'/'+str('_'.join(tid2fit)) #figtitle

            fitter=fit2aimnet(self.savedir,paramout,
                              eaim2fit,
                              dih2fit,
                              emm2fit)  
                               
            multiplicity,phase_offset,fitted_coefficients,min_err_id=fitter.run()

            min_nfunctions=self.nfunctions
            

            if(int(self.nfunctions)!=int(min_err_id)):
               print('\n', file=sys.stdout , flush=True) 
               print('  nfuctions is requested as %d'%(int(self.nfunctions)), file=sys.stdout , flush=True)
               print('  but nfunctions=%s gives min RMSE.'%(int(min_err_id)), file=sys.stdout , flush=True)
               print('  Replacing nfunctions with %d'%(int(min_err_id)), file=sys.stdout , flush=True)
               
               min_nfunctions=int(min_err_id)

            
            fit_fname=str('_'.join(tid2fit))
            best_fit_file=new_fitdir+'/'+fit_fname+'_fitted_coefficients_'+str(min_err_id)+'.dat'
            cp_best_fit_file=self.savedir+'/'+fit_fname+'_fitted_coefficients_'+str(min_err_id)+'.dat'
            shutil.copy(best_fit_file,cp_best_fit_file)
            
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

            print('\n', file=sys.stdout , flush=True)
            print('  %12s\n'%('Running MM with fitted values'), file=sys.stdout , flush=True)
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
            mmener_fit=[(float(str(e).split(' ')[0]))/627.51 for e in np.array(mmener_kcal_fit)]
            
            for mme in mmener_fit:
                print('  %-3s = %8.6f'%('Emm',float(mme)), file=sys.stdout , flush=True)
                
            Erel_mm_fit=[]
            for i,ener in enumerate(mmener_fit):
                enermm=ener
                mine_mm=min(mmener_fit)
                rel_mm=(enermm-mine_mm)*627.51
                Erel_mm_fit.append(rel_mm)

            Erel_mm_fit=np.array(Erel_mm_fit)


            new_tid=tid
            for twsym in self.torsion_with_symbols:
                tsym=twsym.split('-')
                twsym_dih=''
                for _i, ts in enumerate(tsym): 
                    tdigits=''.join(_x for _x in ts if _x.isdigit())
                    twsym_dih=twsym_dih+tdigits
                    if(_i!=len(tsym)-1): twsym_dih=twsym_dih+','               
                if(tid==twsym_dih) :  new_tid=twsym  
                                   
            final_dict=dict()
            
            print('\n', file=sys.stdout , flush=True)
            print('  %12s\n'%('Final relative energies'), file=sys.stdout , flush=True)
            print('  %5s %3s %5s %3s %5s %3s %7s'%('Dih','|','Eaim','|','Emm','|','Emm_fit'), file=sys.stdout , flush=True)
            for i,dv in enumerate(dih2fit):
                e0=eaim2fit[i]
                e1=emm2fit[i]
                e2=Erel_mm_fit[i]
                #aimnet: eaim2fit
                #mm: emm2fit
                #mm fitted: Erel_mm_fit
                wrtstr='  '+'{:>7.1f}'.format(dv)+' | '+'{:>7.2f}'.format(e0)+' | '+'{:>7.2f}'.format(e1)+' | '+'{:>7.2f}'.format(e2)
                print(wrtstr, file=sys.stdout , flush=True)
                
                current_dict=dict()
                #current_dict['dihedral']=dv
                current_dict['E'+self.model+'_'+self.model_name]=e0
                current_dict['Emm_'+self.mm_ff]=e1
                current_dict['Emm_'+self.mm_ff+'_new']=e2
                final_dict[str(dv)]=current_dict
            
            final_dict['coefficient file']=fit_fname+'_fitted_coefficients_'+str(min_err_id)+'.dat'
                
            if(self.plot):
                  
               plot_all(dih2fit,eaim2fit,emm2fit,enervals,Erel_mm_fit,new_tid,figtitle)
               final_dict['fitting results']=str(figtitle+"_fitting.png").split('/')[-1]
               

            json_dict[new_tid]=final_dict
            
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

            
            print('\n', file=sys.stdout , flush=True)
            if(i<len(self.Emm)): print('%s\n'%("-"*80), file=sys.stdout , flush=True) 
            
        #move directories
        for tdir in tordirlist:
            srcd=os.path.join(self.savedir,tdir)
            desd=os.path.join(self.molfiles_dir,tdir)
            shutil.move(srcd,desd)
                    
        self.dict_params_list=dict_params_list
        self.registered_ff_list=registered_ff_list
        self.torsion_list=torsion_list
        
        return json_dict
        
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
        final_dict=self.fit_mm2aim()

        print('\n', file=sys.stdout , flush=True)
        print('%s\n'%("*"*80), file=sys.stdout , flush=True)
        
        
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
            
      get_models=get_calculator(self.settings.model,
                                sol_model_name=None,
                                gas_model_name=self.settings.model_name,
                                esol=False,
                                egas=True,
                                isensemble=self.settings.isensemble,
                                model_no=self.settings.model_no,
                                is_qbc=self.settings.is_qbc,
                                is_NB=False)  
                                   

      _calc,self.model_file_names=get_models.run()

      self.settings.calculator=_calc[0]
            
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
 
   
        
           
       
