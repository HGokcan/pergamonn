import os,sys,glob,shutil

from amber_openmm_tools.ambertools_prep_lig import lig_amber_params
from amber_openmm_tools.ambertools_ready_prot_pdb_fix import prep_prot_for_amber
from amber_openmm_tools.ambertools_complex_top_rst import complex_amber_params
from amber_openmm_tools.openmm_minimize_complex import perform_openmm_min

class calculation_settings():

    def __init__(self):
           
       self.pdbdir=None
       self.pdbfiles=None
              
       self.ligdir=None
       self.ligfiles=None
       
       self.keep_het=None
       self.keep_wat=None
       self.add_chg=0.0
       
       self.logger_f=None
       self.parentdir=''
       self.savedir=None

       self.hetpdb=None
       self.hetpdbdir=None

       self.pdbcode=None
       self.disulf=None                            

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
            print("@ ERROR: Please provide complex")
            print("         pdb directory in config file")
            print("         pdbdir: 'pdb_directory_path'")
            print("         or")
            print("         pdbfile: 'pdb_file'")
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
            print("@ ERROR: Please provide ligand")
            print("         sdf directory in config file")
            print("         ligdir: 'sdf_directory_path'")
            print("         or")
            print("         ligfile: 'ligand_file'")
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
              if('pdbdir' not in config.keys()):   
                  print("@ ERROR: Please provide complex")
                  print("         pdb directory in config file")
                  print("         pdbdir: 'pdb_directory_path'")
                  sys.exit(-1) 
                         
              sdirn=config['pdbdir']+"_mm_min"
              self.savedir=os.path.join(self.outdir,sdirn)
              if not os.path.exists(self.savedir): 
                 os.mkdir(self.savedir)
                 
             
         #this is if we have extra charge due to a coenzyme etc
         #that we cannot compute simply by apo-protein
         #and ligand sdf file
         if('add_chg' in config.keys()): self.add_chg=float(config['add_chg'])
         
         if('keep_het' in config.keys()): self.keep_het=config['keep_het']   
              
         if('keep_wat' in config.keys()): 
            self.keep_wat=config['keep_wat']  

         if('disulfide_cys' in config.keys()): 
             cyx=config['disulfide_cys'].split(',')
             self.disulf=[int(float(c)) for c in cyx]
             
         if('pdbcode' in config.keys()): self.pdbcode=config['pdbcode']
                      
         if(self.keep_het is not None):
            if('hetpdbdir' in config.keys()): 
               self.hetpdbdir=config['hetpdbdir']
            if(self.hetpdbdir is None):
                print("@ ERROR: Please provide directory")
                print("         where organic molecule in keep_het is located")
                print("         hetpdbdir: pdb_directory_path")
                sys.exit(-1)       
            if('hetpdb' in config.keys()): 
               self.hetpdb=config['hetpdb']
            if(self.hetpdb is None):
                print("@ ERROR: Please provide pdb file of")
                print("         the organic molecule in keep_het")
                print("         hetpdb: keep_het.pdb")
                sys.exit(-1)
         


         if(self.pdbcode is None):
                print("@ ERROR: Please provide pdb code which will be used")
                print("         to access complex pdb files")
                print("         pdbcode: pdb_name")
                sys.exit(-1)     
         
         

         if(self.disulf is None):
                print("@ WARNING: Assuming that there is no CYS residue")
                print("           involved in disulfide bridges since ")
                print("           no information is provided. If the protein has")
                print("           CYS residues involved in disulfide bridges")
                print("           this information should be provided with")
                print("           residue numbers seperated by comma.")
                print("              e.g. disulfide_cys: 15,36,48,73")
        

            
            
class perform_mm_min:

    def __init__(self,ligsdf,pdbcode,ligdir=None,plpdbdir=None,
                      disulfides=None,
                      hetfiles=None,ff='gaff2',
                      chg_type='bcc',ligname=None,hetmol=None,
                      opttol=4.184,relax='sc',nsteps=None,restrain=True,
                      silent=True,clean=True):
    
    
        self.ligsdf = ligsdf #ligand sdf file(s)
        self.pdbcode  = pdbcode  # will be used for protein-ligand complex pdb(s)
        self.lig_chg = None
        self.ligname = ligname
        self.hetmol = hetmol
        self.hetfiles= hetfiles
        self.disulfides=disulfides
        self.clean=clean
        self.min_out=None

        self.opttol=opttol 
        self.nsteps=nsteps
        self.restrain=restrain
        self.relax=relax
        
        if(ligdir is None): self.ligdir=os.getcwd()
        else: self.ligdir=ligdir

        if(plpdbdir is None): self.plpdbdir=os.getcwd()
        else: self.plpdbdir=plpdbdir

        self.ff=ff
        self.chg_type=chg_type
        self.amber=False
        self.silent=silent
    

    #check if ambertools exists  
    def check_ambertools(self):
 
        ambertool=['antechamber','parmchk2','tleap']

        path1 = shutil.which(ambertool[0]) 
        path2 = shutil.which(ambertool[1]) 
        path3 = shutil.which(ambertool[2])

        if path1 is None:
            print('antechamber doesnt exists. please install ambertools\n')
            sys.exit(-1)
        elif path2 is None:
            print('parmchk2 doesnt exists. please install ambertools\n')
            sys.exit(-1)
        elif path3 is None:
            print('tleap doesnt exists. please install ambertools\n')
            sys.exit(-1)
        else:
            if(not self.silent):
               print("\n")
               print('Using...')
               print('antechamber : %s'%(path1)) 
               print('parmchk2    : %s'%(path2)) 
               print('tleap       : %s'%(path3))  
               print('\n') 
                
            self.amber=True

    
    
    def handle_ligand(self,lig,lname):
 
        prepper = lig_amber_params(lig,ff=self.ff,chg_type=self.chg_type,
                                   ligname=lname,silent=self.silent,
                                   clean=self.clean)
                                   
        lfrcmod,llib,lmolfile=prepper.get_lig_params()
        
        return lfrcmod,llib,lmolfile
        
    
    def run_min(self):
     
        self.check_ambertools()
        
        min_pdbs=[]
        
        if(self.amber):
           
           if(type(self.ligsdf)!=list):       
               l=[self.ligsdf]
               self.ligsdf=l
   
           for lig in self.ligsdf: 
               ligf=os.path.join(self.ligdir,lig)
               pl=self.pdbcode+"_"+lig.split(".")[0]+".pdb"
               pl_out=self.pdbcode+"_"+lig.split(".")[0]+"_2.pdb"
               plf=os.path.join(self.plpdbdir,pl)
               plf2=os.path.join(self.plpdbdir,pl_out)

               #1st make sure protein residue names are 
               #compatible with their protonation states     
               #and get the name of ligand          

               fixer=prep_prot_for_amber(plf,outpdb=plf2,hetmol=self.hetmol,
                                         disulfs=self.disulfides,haveH=True)
               lname=fixer.fix_pdb()
               
               #1st handle ligand
               lfrcmod,llib,lmolf=self.handle_ligand(ligf,lname)
              
               
               #prepare complex
               PL_prepper=complex_amber_params(plf,plf2,
                                               lfrcmod,llib,lmolf,
                                               hetfiles=self.hetfiles,
                                               lname=lname,
                                               silent=self.silent,
                                               clean=self.clean)
      
               Ctop,Crst,Cpdb=PL_prepper.get_complex_top_rst()
               
               #now perform min
               fhead=plf.split('.')[0]
               minimizer=perform_openmm_min(fhead,Ctop,Crst,
                                            opttol=self.opttol,
                                            nsteps=self.nsteps,
                                            restrain=self.restrain,
                                            relax=self.relax,
                                            silent=self.silent,
                                            clean=self.clean)
               min_out=minimizer.run()
               min_pdbs.append(min_out)
               
               #clean
               #give user flexibility in case they want to keep
               #the complex files
               if(self.clean):
                   os.remove(lfrcmod)
                   os.remove(llib)
                   os.remove(lmolf)
                   os.remove(plf2)
                   os.remove(Ctop)
                   os.remove(Crst)
                   os.remove(Cpdb)               
               
        if(self.hetfiles is not None and self.clean):
           os.remove(self.hetfiles[0])
           os.remove(self.hetfiles[1])
           os.remove(self.hetfiles[2])
        
    
        return min_pdbs    
    
    
def run_mm_minimizer(config=None):

      if(config is None):
         print('Error: there is no settings file is provided with --config')
         sys.exit(-1)

      settings=calculation_settings() 
      settings.read_config(config)
      
      if not os.path.exists(settings.savedir): 
          os.mkdir(settings.savedir)
          
      #first check if we have hetatm
      #so we can prepare paramters for it
      hetparams=None
      if settings.keep_het is not None:
         hetin=os.path.join(settings.hetpdbdir,settings.hetpdb)  
         prepper = lig_amber_params(hetin,chg=settings.add_chg,
                                    ff='gaff2',chg_type='bcc',
                                    ligname=settings.keep_het,clean=True)
                                    
         Hfrcmod,Hlib,Hmolfile=prepper.get_lig_params()
         hetparams=[Hfrcmod,Hlib,Hmolfile]

      
      mm_min=perform_mm_min(settings.ligfiles,
                            settings.pdbcode,
                            ligdir=settings.ligdir,
                            plpdbdir=settings.pdbdir,
                            disulfides=settings.disulf,
                            hetfiles=hetparams,
                            hetmol=settings.keep_het,
                            opttol=4.184,
                            relax='sc',
                            nsteps=500,
                            restrain=True,
                            silent=True,
                            clean=True)
                            
      min_pdbs=mm_min.run_min()  

      for mout in min_pdbs:
          moutname=mout.split("/")[-1].split('_min_')[0]+".pdb"
          destf=os.path.join(settings.savedir,moutname)
          os.rename(mout,destf)
          
      print("\n")    
      print("MINIMIZED STRUCTURES CAN BE FOUND UNDER : ")
      print("%s"%(settings.savedir))
      print("\n")    
          
        
    
    
    