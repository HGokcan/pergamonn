import os,sys,glob,shutil
import yaml
from openbabel import pybel

from amber_openmm_tools.ambertools_prep_lig import lig_amber_params
from amber_openmm_tools.ambertools_ready_prot_pdb_fix import prep_prot_for_amber
from amber_openmm_tools.ambertools_complex_top_rst import complex_amber_params
from amber_openmm_tools.openmm_minimize_complex import perform_openmm_min
from pergamonn import pergamonn_header

def print_header(config_dict):
    #Calvin S https://patorjk.com/software/taag/#p=display&f=Graffiti&t=Type%20Something%20
    print("""
┌┬┐┌┬┐  ┌┬┐┬┌┐┌┬┌┬┐┬┌─┐┌─┐┌┬┐┬┌─┐┌┐┌
││││││  ││││││││││││┌─┘├─┤ │ ││ ││││
┴ ┴┴ ┴  ┴ ┴┴┘└┘┴┴ ┴┴└─┘┴ ┴ ┴ ┴└─┘┘└┘
    """, file=sys.stdout , flush=True) 
    print('---------------------------------------------------------------------------------', file=sys.stdout , flush=True)    
    print("\n\n", file=sys.stdout , flush=True)
    for key,val in config_dict.items():
        print('%-32s : %-50s'%(str(key),str(val)), file=sys.stdout , flush=True)
    print('\n', file=sys.stdout , flush=True)    
    print('---------------------------------------------------------------------------------', file=sys.stdout , flush=True)    
    print("\n\n", file=sys.stdout , flush=True)
    
    
class calculation_settings():

    def __init__(self):
           
       self.pdbdir=None
       self.pdbfiles=None
              
       self.ligdir=None
       self.ligfiles=None
       
       
       self.inp_dir=None #use it with PL_file_pair
       self.pl_file_pair=None 
       
       
       self.keep_het=None
       self.keep_wat=False
       self.add_chg=0
       self.ion='ion'
       
       self.logger_f=None
       self.parentdir=''
       self.savedir=None

       self.hetpdb=None
       self.hetpdbdir=None

       #self.pdbcode=None
       self.disulf=None     
       
       self.implicit=None   
       self.nsteps=1000     
       self.warnings=[]    
       
       self.clean=True      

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
            'pdbfile' not in config.keys() and 
            'pl_file_pair' not in config.keys()):   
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
                 self.pdbfiles.append(self.pdbdir+'/'+f)
                      
         elif('pdbfile' in config.keys()): 
             if (self.pdbdir is None): self.pdbdir=os.getcwd()
             self.pdbfiles=config['pdbfile'].split(',')
             
         #print(self.pdbfiles)
         #--------------------------------------------
         #Ligand SDF directory
         if('ligdir' not in config.keys() and 
            'in_sdf' not in config.keys() and 
            'pl_file_pair' not in config.keys()):   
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
                 self.ligfiles.append(self.ligdir+'/'+f)     
                 
         elif('in_sdf' in config.keys()): 
             if (self.ligdir is None): self.ligdir=os.getcwd()
             self.ligfiles=config['in_sdf'].split(',')
         
         else:
             self.ligdir=self.pdbdir
             self.ligfiles=[]
             for f in glob.glob1(self.ligdir,"*.sdf"):
                 self.ligfiles.append(f)                

         #if a PL file pair is given
         self.inp_dir=self.parentdir
         if('inp_dir' in config.keys()): self.inp_dir=config['inp_dir']
         if('pl_file_pair' in config.keys()): 
            fpair=str(config[pl_file_pair]).split(',')
            self.pl_file_pair=[os.path.join(self.inp_dir,f) for f in fpair]
            self.pdbfiles=[self.pl_file_pair[0]]
            self.ligfiles=[self.pl_file_pair[1]]
            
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
              sdirn="mm_min"
              self.savedir=os.path.join(self.parentdir,sdir)
              
         if not os.path.exists(self.savedir): 
            os.mkdir(self.savedir)

         if('clean' in config.keys()): self.clean=int(float(config['clean']))

                   
         #this is if we have extra charge due to a coenzyme etc
         #that we cannot compute simply by apo-protein
         #and ligand sdf file
         if('add_chg' in config.keys()): self.add_chg=float(config['add_chg'])
         
         if('keep_het' in config.keys()): self.keep_het=config['keep_het']   
              
         if('keep_wat' in config.keys()): 
            self.keep_wat=config['keep_wat']  

         if('ion' in config.keys()): 
            ion=str(config['ion'])
            self.ion=ion.lower() 
            
         if('disulfide_cys' in config.keys()): 
             cyx=config['disulfide_cys'] #.split(',')
             self.disulf=[c for c in cyx]
             
         #if('pdbcode' in config.keys()): self.pdbcode=config['pdbcode']

         if('implicit' in config.keys()): self.implicit=config['implicit']
         if('nsteps' in config.keys()): self.nsteps=int(float(config['nsteps']))

                          
         if(self.keep_het is not None):
            if('hetpdbdir' in config.keys()): 
               self.hetpdbdir=config['hetpdbdir']
            if(self.hetpdbdir is None):
                """
                print("@ ERROR: Please provide directory", file=sys.stdout , flush=True)
                print("         where organic molecule in keep_het is located", file=sys.stdout , flush=True)
                print("         hetpdbdir: pdb_directory_path", file=sys.stdout , flush=True)
                sys.exit(-1)  
                """
                self.hetpdbdir=self.pdbdir

            if('hetpdb' in config.keys()): 
               hetpdb=config['hetpdb']
               if( len(self.hetpdb.split())!=1 ):
                   self.hetpdb=os.path.join(self.hetpdbdir,hetpdb)
               else:
                   self.hetpdb=hetpdb    
            """   
            if(self.hetpdb is None):
                print("@ ERROR: Please provide pdb file of", file=sys.stdout , flush=True)
                print("         the organic molecule in keep_het", file=sys.stdout , flush=True)
                print("         hetpdb: keep_het.pdb", file=sys.stdout , flush=True)
                sys.exit(-1)
            """ 
         
         if(self.disulf is None):

                wtxt='\n'
                wtxt=wtxt+"@ WARNING: Assuming that there is no CYS residue\n"
                wtxt=wtxt+"           involved in disulfide bridges since\n"
                wtxt=wtxt+"           no information is provided. If the protein has\n"
                wtxt=wtxt+"           CYS residues involved in disulfide bridges\n"
                wtxt=wtxt+"           this information should be provided with\n"
                wtxt=wtxt+"           residue numbers and chain ids in a list such as\n"
                wtxt=wtxt+"              [[216,420,A,A],[278,443,A,A],[330,380,A,A]]\n"
                
                self.warnings.append(wtxt)

            
            
class perform_mm_min:

    def __init__(self,ligsdf,pl_pair=None,ligdir=None,pdbdir=None,savedir=None,
                      disulfides=None,
                      hetfiles=None,ff='gaff2',
                      chg_type='bcc',ligname=None,hetmol=None,keep_wat=False,keep_ion='ion',
                      opttol=4.184,relax='sc',nsteps=None,restrain=True,
                      implicit=None,silent=True,clean=True):
    
    
        self.ligsdf = ligsdf #ligand sdf file(s)
        self.pl_pair=pl_pair
        #self.pdbcode  = pdbcode  # will be used for protein-ligand complex pdb(s)
        self.lig_chg = None
        self.ligname = ligname
        self.hetmol = hetmol
        self.hetfiles= hetfiles
        self.keep_wat=keep_wat
        self.keep_ion=keep_ion
        self.disulfides=disulfides
        self.clean=clean
        self.min_out=None

        self.opttol=opttol 
        self.nsteps=nsteps
        self.restrain=restrain
        self.relax=relax
        
        if(ligdir is None): self.ligdir=os.getcwd()
        else: self.ligdir=ligdir

        if(pdbdir is None): self.pdbdir=os.getcwd()
        else: self.pdbdir=pdbdir

        if(savedir is None): self.savedir=os.getcwd()
        else: self.savedir=savedir


        self.ff=ff
        self.chg_type=chg_type
        self.amber=False
        self.silent=silent
        self.implicit=implicit 
        self.ss_bonds=None

    #check if ambertools exists  
    def check_ambertools(self):
 
        ambertool=['antechamber','parmchk2','tleap']

        path1 = shutil.which(ambertool[0]) 
        path2 = shutil.which(ambertool[1]) 
        path3 = shutil.which(ambertool[2])

        if path1 is None:
            print('antechamber doesnt exists. please install ambertools\n', file=sys.stdout , flush=True)
            sys.exit(-1)
        elif path2 is None:
            print('parmchk2 doesnt exists. please install ambertools\n', file=sys.stdout , flush=True)
            sys.exit(-1)
        elif path3 is None:
            print('tleap doesnt exists. please install ambertools\n', file=sys.stdout , flush=True)
            sys.exit(-1)
        else:
            if(not self.silent):
               print("\n", file=sys.stdout , flush=True)
               print('Using...', file=sys.stdout , flush=True)
               print('antechamber : %s'%(path1), file=sys.stdout , flush=True) 
               print('parmchk2    : %s'%(path2), file=sys.stdout , flush=True) 
               print('tleap       : %s'%(path3), file=sys.stdout , flush=True)  
               print('\n', file=sys.stdout , flush=True) 
                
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
        min_ligs=[]
        
        if(self.amber):
           
           if(type(self.ligsdf)!=list):       
               l=[self.ligsdf]
               self.ligsdf=l
   
           for lig in self.ligsdf: 
               
               if(self.pl_pair is None):
                  ligf=os.path.join(self.ligdir,lig)
               
                  protf_name=lig.split('/')[-1].split('_ligands')[0]+'_protein.pdb'
                  protf=os.path.join(self.pdbdir,protf_name)   
                  prot_out=os.path.join(self.savedir,protf_name)
                  #protf=os.path.join(self.pdbdir,self.pdbcode+'_protein.pdb')
                  #prot_out=os.path.join(self.savedir,self.pdbcode+'_protein.pdb')
                  
               else:
                  ligf=lig
                  protf=self.pl_pair[0]
                  protf_name=protf.split('/')[-1].split('.')[0]
                  prot_out=os.path.join(self.savedir,protf_name)
               
               #1st make sure protein residue names are 
               #compatible with their protonation states     
               #and get the name of ligand          

               fixer=prep_prot_for_amber(protf,outpdb=prot_out,disulfs=self.disulfides,
                                         haveH=True,
                                         hetmol=self.hetmol,
                                         keep_wat=self.keep_wat,
                                         keep_ion=self.keep_ion)
                
               self.ss_bonds=fixer.fix_pdb()

               #now prepare ligands and protein-ligand complexes                                         
               mols = list(pybel.readfile('sdf', lig))
               for idx,mol in enumerate(mols):
                  
                  print('Performing calculations for %s...\n'%(mol.title), file=sys.stdout , flush=True)
                  
                  """
                  moltitles=mol.title.split(' ')
                  if( len(moltitles)!=1 ):
                      new_mol_title='_'.join(moltitles)
                  else:
                      new_mol_title=mol.title    

                  molf=os.path.join(self.savedir,new_mol_title+'.sdf')
                  
                  with open(molf, 'w') as f_out:
                        f_out.write(mol.write('sdf'))
                  """
                  molf=lig
                  new_mol_title='' #mol.title
                        
                  #1st handle ligand
                  lfrcmod,llib,lmolf=self.handle_ligand(molf,'LIG')
                 
                  #now prepare complex
                  '''
                  print('prot_out:',prot_out,file=sys.stdout)
                  print('lfrcmod,llib,lmolf',lfrcmod,llib,lmolf,file=sys.stdout)
                  print('self.ss_bonds',self.ss_bonds,file=sys.stdout)
                  print('self.hetfiles',self.hetfiles,file=sys.stdout)
                  print('new_mol_title',new_mol_title,file=sys.stdout)
                  '''
                  
                  PL_prepper=complex_amber_params(prot_out,
                                                  lfrcmod,llib,lmolf,
                                                  ssbonds=self.ss_bonds,
                                                  hetfiles=self.hetfiles,
                                                  lname=new_mol_title,
                                                  silent=self.silent,
                                                  clean=self.clean)
                                                  
                  Ctop,Crst=PL_prepper.get_complex_top_rst()
                  
                 
                  #now perform min

                  fhead=prot_out.split('.')[0] #plf.split('.')[0]
                  '''
                  print('fhead',fhead,file=sys.stdout)
                  print('Ctop,Crst',Ctop,Crst,file=sys.stdout)
                  '''
                  minimizer=perform_openmm_min(fhead,Ctop,Crst,ligname='LIG',
                                               opttol=self.opttol,
                                               nsteps=self.nsteps,
                                               restrain=self.restrain,
                                               relax=self.relax,
                                               implicit=self.implicit,
                                               silent=self.silent,
                                               clean=self.clean)
                                               
                  min_complex,mm_coord=minimizer.run()
                  #print('min_complex: ',min_complex,file=sys.stdout)
                  '''
                  #GET PROTEIN AND LIGAND MINIMIZED STRUCTURES
                  '''
                  #get only protein
                  with open(min_complex,'r') as f:
                       if(self.hetmol is not None):
                          filedata = [line for line in f if ('ATOM' in line or self.hetmol in line or 'END' in line)] 
                       else:
                          filedata = [line for line in f if ('ATOM' in line or 'END' in line)] 
                          
                          
                  #print('prot_out',prot_out,file=sys.stdout)
                  if(self.pl_pair is None):
                     pdbout=prot_out.split('_protein')[0]+'_'+new_mol_title+'protein.pdb'
                  else:
                     pdbout=prot_out.split('.')[0]+'_'+new_mol_title+'protein.pdb'
                        
                  with open(pdbout, 'w') as f:
                       for l in filedata:
                           f.write(l)
                            
                  os.remove(min_complex)
                  
                  #update ligand coord and write out
                  for a, c in zip(mol.atoms, mm_coord):
                      a.OBAtom.SetVector(*c)
                  
                  """
                  if(self.pl_pair is None):
                     ligout=prot_out.split('_protein')[0]+'_'+new_mol_title+'_ligands.sdf'
                  else:
                     ligout=prot_out.split('.')[0]+'_'+new_mol_title+'_ligands.sdf' 
                  """      
                  if(self.pl_pair is None):
                     ligout=prot_out.split('_protein')[0]+'_'+new_mol_title+'ligands.sdf'
                  else:
                     ligout=prot_out.split('.')[0]+'_'+new_mol_title+'ligands.sdf'
                     
                  with open(ligout, 'w') as f_out:
                       f_out.write(mol.write('sdf'))
                  #os.remove(molf)           
                  
                  print('  %-20s : %-30s'%('minimized protein',pdbout.split('/')[-1]), file=sys.stdout , flush=True)
                  print('  %-20s : %-30s'%('minimized ligand',ligout.split('/')[-1]), file=sys.stdout , flush=True)
                  
                  '''
                  #clean
                  '''
                  #give user flexibility in case they want to keep
                  #the complex files
                  if(self.clean):
                      os.remove(lfrcmod)
                      os.remove(llib)
                      os.remove(lmolf)                     
                      os.remove(Ctop)
                      os.remove(Crst)               

                  print("\n", file=sys.stdout , flush=True)
                  print("%s"%('-'*80), file=sys.stdout , flush=True) 
                  print("\n", file=sys.stdout , flush=True)
        
               if(self.clean and prot_out!=pdbout):
                  os.remove(prot_out)

                                                
        if(self.hetfiles is not None and self.clean):
           for hetfiles in self.hetfiles:
               os.remove(hetfiles[0])
               os.remove(hetfiles[1])
               os.remove(hetfiles[2])
        
       
def split_prot_het(pdbin,inp_het,savedir=None):

    hetmol=''
    prot=''
    prev_resno=''
    hetmols=[]
    resnums=[]
    
    f = open(pdbin, "r")
    for i,lines in enumerate(f.readlines()):
        if lines.startswith('ATOM') or lines.startswith('HETATM'):
           line = lines.rstrip('\n')
           resname=line[17:20].strip()
           resno=line[22:26].strip()
           
           if(resname!=inp_het):  
              prot=prot+lines
           
           else:
        
              if(resno not in resnums):
                 resnums.append(resno)
                 if(i!=0 and hetmol!=''):
                    hetmols.append(hetmol)

                 hetmol=lines
                 
              else:
                 hetmol=hetmol+lines   
                        
           
    f.close() 
    hetmols.append(hetmol)

    if(len(hetmols)==0): 
       resnums=['']

    #write out hetmols   
    hetouts=[]
    if(savedir is None):
       wrtdir=os.path.dirname(pdbin)
    else:
       wrtdir=savedir
          
    for i,het in enumerate(hetmols):
        heto=wrtdir+'/'+inp_het+resnums[i]+'.pdb'
        hetouts.append(heto)
        
        het=het+'END'
        with open(heto,'w') as ofile:
            ofile.write(het)
          
    #write out protein pdb file
    #destf=pdbin.split('.')[0]+'_original.pdb'
    #os.rename(pdbin,destf)
    pdbname=pdbin.split('/')[-1]
    
    pdbout=os.path.join(wrtdir,pdbname)
    prot=prot+'END'
         
    with open(pdbout, 'w') as pfile:
         pfile.write(prot)                

    return pdbout,hetouts       
        
    
def run_mm_minimizer(config=None,wrtheader=True):

         
      if(config is None):
         print('Error: there is no settings file is provided with --config')
         sys.exit(-1)

      settings=calculation_settings() 
      settings.read_config(config)
      
      if(settings.logger_f is not None):
         old_stdout = sys.stdout
         log_file = open(settings.logger_f,"w")
         sys.stdout = log_file
               
      if(wrtheader):
         pergamonn_header()
         pr_config=dict()
         
         pr_config['Ligand files']=[f.split('/')[-1] for f in settings.ligfiles]
         pr_config['PDB files']=[f.split('/')[-1] for f in settings.pdbfiles]
 
         pr_config['Output directory']=settings.savedir

         if(settings.keep_het is not None):
            pr_config['Heteroatoms']=settings.keep_het         
         if(int(settings.add_chg)!=0):
            pr_config['Extra charge for heteroatoms']=settings.add_chg
         if(settings.keep_wat):
            pr_config['Keep waters']=settings.keep_wat
         if(settings.ion!='ion'):
            pr_config['Keep ion']=settings.ion
            
         if(settings.disulf is not None):
            pr_config['Atoms forming disulfide bridges']=settings.disulf            
         if(settings.implicit is not None):
            pr_config['Implicit solvent']=settings.implicit 
             
         pr_config['Number of minimization steps']=settings.nsteps       
         
              
         print_header(pr_config)
         
      if(len(settings.warnings)!=0):
         for wtxt in settings.warnings:
             print(wtxt,file=sys.stdout , flush=True)
             

      if not os.path.exists(settings.savedir): 
          os.mkdir(settings.savedir)
          
       
      newligs=[] 
      for lf in settings.ligfiles:
         mols = list(pybel.readfile('sdf', lf))
         
         if(len(mols)>1):
            mymolfiles=[]
            molnames=[m.title for m in mols]
            for i,m in enumerate(mols):
                fbase=lf.split('_ligands')[0].split('/')[-1]
                newmolf=os.path.join(settings.ligdir,fbase+'_'+molnames[i]+'_ligands.sdf')
                newprotf=os.path.join(settings.ligdir,fbase+'_'+molnames[i]+'_protein.pdb')
                with open(newmolf, 'w') as f_out:
                   f_out.write(m.write('sdf'))
                   
                oldpdb=lf.split('_ligands')[0]+'_protein.pdb'   
                shutil.copy(oldpdb,newprotf)
                mymolfiles.append(newmolf)
            
            newligs.extend(mymolfiles)                
       
      #print('settings.ligfiles',settings.ligfiles,file=sys.stdout) 
      #print('newligs',newligs,file=sys.stdout)
      
      updated_list=False
      if(len(newligs)!=0):
         settings.ligfiles= newligs 
         updated_list=True     
         
      #print('new settings.ligfiles',settings.ligfiles,file=sys.stdout) 
   
      #first check if we have hetatm
      #so we can prepare paramters for it
      hetparams=[]
      prot_outs=[]
      het_outs=[]
      
      if settings.keep_het is not None:
         
         if(settings.hetpdb is None):
           settings.hetpdb=[]
           
           for i,lig in enumerate(settings.ligfiles):
             protf_name=lig.split('/')[-1].split('_ligands')[0]+'_protein.pdb'
             protf=os.path.join(settings.pdbdir,protf_name)
             pout,hetout=split_prot_het(protf,settings.keep_het,
                                        savedir=settings.savedir)
             prot_outs.append(pout)
             het_outs.extend(hetout)
             settings.hetpdb.append(hetout)
             settings.pdbdir=settings.savedir

             for i,hetpdb in enumerate(hetout):
               if(i==0): conv=False
               else: conv=True
               
               prepper = lig_amber_params(hetpdb,chg=settings.add_chg,
                                          ff='gaff2',chg_type='bcc',
                                          ligname=settings.keep_het,clean=settings.clean,
                                          cofactor=True,pdb2mol=conv)

               if(not conv):
                  Hfrcmod,Hlib,Hmolfile=prepper.get_lig_params()
                  params=[Hfrcmod,Hlib,Hmolfile] 
                  hetparams.append(params)                
               else:
                  Hmolfile=prepper.get_lig_params()
                  params=[hetparams[0][0],hetparams[0][1],Hmolfile] 
                  hetparams.append(params)
         
         else:

            #hetin=os.path.join(settings.hetpdbdir,settings.hetpdb)  
            prepper = lig_amber_params(settings.hetpdb,chg=settings.add_chg,
                                    ff='gaff2',chg_type='bcc',
                                    ligname=settings.keep_het,clean=settings.clean)
                                    
            Hfrcmod,Hlib,Hmolfile=prepper.get_lig_params()
            hetparams=[Hfrcmod,Hlib,Hmolfile]
            

      else: hetparams=None
      #print('hetparams',hetparams,file=sys.stdout)
      
      for ligf in settings.ligfiles:
          ligsdf=[ligf]
          #print('ligsdf',ligsdf,file=sys.stdout)
          mm_min=perform_mm_min(ligsdf,
                            pl_pair=settings.pl_file_pair,
                            ligdir=settings.ligdir,
                            pdbdir=settings.pdbdir,
                            savedir=settings.savedir,
                            disulfides=settings.disulf,
                            hetfiles=hetparams,
                            hetmol=settings.keep_het,
                            keep_wat=settings.keep_wat,
                            keep_ion=settings.ion,
                            opttol=4.184,
                            relax='sc',
                            nsteps=settings.nsteps,
                            restrain=True,
                            implicit=settings.implicit,
                            silent=True,
                            clean=settings.clean)
                            
          mm_min.run_min() 


      if(updated_list):
         for f in  settings.ligfiles:
             pf=f.split('_ligands')[0]+'_protein.pdb'
             os.remove(f)
             os.remove(pf)
     
      if(settings.logger_f is not None):
         sys.stdout = old_stdout
         log_file.close() 
      
         if os.path.exists(settings.logger_f):
            srcf=settings.logger_f
            dest=settings.savedir+"/"+srcf.split('/')[-1]
            shutil.move(srcf, dest) 
            
      if (settings.keep_het is not None and settings.clean):
         for p in prot_outs: 
            if(os.path.exists(p)):
               os.remove(p)
         for h in het_outs: 
            if(os.path.exists(h)):
              os.remove(h)
          
                        
    
         
    