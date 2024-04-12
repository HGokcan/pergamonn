import sys
import os
import string
import numpy as np 
import collections
import shutil
from openbabel import pybel
from openmm.app import PDBFile, Modeller
from openff.toolkit import Molecule
import openmm.app as app
from openmm import unit

import optparse
from .compute_charge import comp_chg
from .ambertools_antechamber import amber_antechamber


acceptedResidues = ['ALA', 'ASN', 'CYS', 'GLU', 'HIS', 'LEU', 
                    'MET', 'PRO', 'THR', 'TYR', 'ARG', 'ASP', 
                    'GLN', 'GLY', 'ILE', 'LYS', 'PHE', 'SER', 
                    'TRP', 'VAL', 'ASH', 'GLH', 'HID', 'HIE',
                    'HIP', 'HOH', 'DA', 'DG', 'DC', 'DT', 'DI']
                    

class combine_prot_lig:
    def __init__(self,prot,lig,keep_hetatm=True,keep_wat=True):
        
        self.prot=prot
        self.oldprot=prot
        self.pdbcode=prot.split('.')[0]
        self.ligsdf = lig
        self.last_ch_id='X'
        self.last_res_no=1000
        self.last_atom_no=10000
        self.dir_molsdf=prot.split('.')[0]+'_ligand_sdf'
        self.dir_molpdb=prot.split('.')[0]+'_ligand_pdb'
        self.dir_complex=prot.split('.')[0]+'_ligand_complex_pdb'
        self.dir_ante=prot.split('.')[0]+'_antechamber'
        self.dir_prot=prot.split('.')[0]+'_prot_pdb'
        self.dir_err=prot.split('.')[0]+'_error'
        self.dir_newpdb=prot.split('.')[0]+'_pdb_outs'
        self.have_duplicate=False
        self.keep_hetatm=keep_hetatm
        self.keep_wat=keep_wat
        self.hetpdb=[]
        
        #self.savings=[self.dir_molsdf,self.dir_molpdb,self.dir_complex,self.dir_ante,self.dir_prot,self.dir_err,self.dir_newpdb]
          

    def check_dupl_atoms(self):
        #sometimes other organic molecules have
        #atoms with same names
        #checking and replacing those cases
        #so we do not have issue with openmm
        
        with open(self.prot, "r") as f1:
           lines1 = f1.readlines()

        a=[]
        prev_res='ALA'
        lno=0

        for i,line in enumerate(lines1):

            if("HETATM" in line): 
               current_res=line[22:26].strip()

               if(current_res!=prev_res):
                   if(len(a)!=0): 
                      xx=[item for item, count in collections.Counter(a).items() if count > 1]
                      if(len(xx)>0):
                         self.have_duplicate=True
                         for x in xx:
                             startwhites = x[:len(x)-len(x.lstrip())]
                             xi=[lno[j] for j,item in enumerate(a) if item==x][1:]
                             
                             for j,item in enumerate(xi):
                                 newstr=startwhites+x.strip()+str(j+1)
                                 l=lines1[item]
                                 nl=l.replace(x,newstr)
                                 lines1[item]=nl
    
                   a=[]
                   lno=[]
                                    
               if(current_res==prev_res or len(a)==0):
                  a.append(line[12:16])
                  lno.append(i)

               prev_res=current_res
               
        if(self.have_duplicate):
           newpdb=self.pdbcode+'_mod.pdb'
           with open(newpdb, "w") as w:
              for line in lines1:
                   w.write(line) 
           self.prot=newpdb                 
                             
    def openmm_extract_organic(self):
        protein_pdb = PDBFile(self.prot)
        modeller = Modeller(protein_pdb.topology, protein_pdb.positions)

        #most of this is obtained by going through pdbfixer
                 
        for chain in modeller.topology.chains():
          chid=chain.id
          chainResidues = list(chain.residues())
          for residue in chain.residues():
           
               #if residue is not in the accepted residues list
              if(residue.name not in acceptedResidues):
                 
                 newTopology = app.Topology()
                 newPositions = []*unit.nanometer
                 newAtoms = []
                 existingAtomMap={}
                 newChain = newTopology.addChain(chid)
                 newResidue = newTopology.addResidue(residue.name, newChain, residue.id, residue.insertionCode)

                 for atom in residue.atoms():
                     newAtom = newTopology.addAtom(atom.name, atom.element, newResidue)
                     newPositions.append(protein_pdb.positions[atom.index])
                     existingAtomMap[atom] = newAtom
                        
                 newTopology.setUnitCellDimensions(protein_pdb.topology.getUnitCellDimensions())
                 newTopology.createStandardBonds()       
                 
                 for a1,a2 in protein_pdb.topology.bonds():
                    if a1 in existingAtomMap and a2 in existingAtomMap and (a1.residue.name not in app.Topology._standardBonds or a2.residue.name not in app.Topology._standardBonds):
                       newTopology.addBond(existingAtomMap[a1], existingAtomMap[a2])                 
                 
                 resmodeller=Modeller(newTopology, newPositions) 

                 self.hetpdb.append(residue.name+'.pdb')
                 with open(residue.name+'.pdb', 'w') as fo:
                    PDBFile.writeFile(resmodeller.topology, resmodeller.positions, fo,keepIds=True)

                 print('Found non-protein residue. Writing to %s\n'%(residue.name+'.pdb'))
                 
                 
                                                        
    def openmm_combine(self,mol_in,output_complex):
        
        protein_pdb = PDBFile(self.prot) #pdb

        modeller = Modeller(protein_pdb.topology, protein_pdb.positions)

        ligand_mol = Molecule.from_file(mol_in) #sdf
        lig_top = ligand_mol.to_topology()
        modeller.add(lig_top.to_openmm(), lig_top.get_positions().to_openmm())
        with open(output_complex, 'w') as outfile:
             PDBFile.writeFile(modeller.topology, modeller.positions, outfile,keepIds=True)


    def remove_het(self):
        newpdb=self.pdbcode+'_mod.pdb'

        with open(self.prot, "r") as f1:
           lines1 = f1.readlines()
                   
        with open(newpdb, "w") as w:
           for line in lines1:
               if(not self.keep_wat):
                  if('HETATM' not in line and 'HOH' not in line):
                      w.write(line) 
               else:
                  if('HETATM' not in line or 'HOH' in line):
                      w.write(line) 
                                                              
        self.prot=newpdb       
    

    def remove_wat(self):
               
        newprot=self.pdbcode+'_mod.pdb'
        newpdb=self.pdbcode+'_nowat.pdb'
        
        with open(self.prot, "r") as f1:
           lines1 = f1.readlines()
                   
        with open(newpdb, "w") as w:
           for line in lines1:
               if('HOH' not in line):
                      w.write(line) 
                     
        os.rename(newpdb,newprot)     
                                    
        self.prot=newprot
                                                
    def generate_complex(self):

        if( not os.path.exists(self.dir_molsdf)): os.mkdir(self.dir_molsdf)
        if( not os.path.exists(self.dir_complex)): os.mkdir(self.dir_complex)
        if( not os.path.exists(self.dir_molpdb)): os.mkdir(self.dir_molpdb)
        if( not os.path.exists(self.dir_ante)): os.mkdir(self.dir_ante)
        if( not os.path.exists(self.dir_prot)): os.mkdir(self.dir_prot)
        if( not os.path.exists(self.dir_err)): os.mkdir(self.dir_err)        

        if(self.keep_hetatm):
            self.check_dupl_atoms()
        
            if(self.have_duplicate):
               print('\n')
               print('Duplicate atoms exists for HETATM entries')
               print('Fixed them and wrote %s .'%(self.pdbcode+'_mod.pdb'))
               print('Prep will continue with %s .'%(self.pdbcode+'_mod.pdb'))
               print('\n')
        
               #now check if there is any organic molecule 
               #other than accepted residues:
               self.openmm_extract_organic()
        
        else:
            self.remove_het() 
        
        if(not self.keep_wat):
            self.remove_wat()
            
          
        #read ligand sdf file
        mols = list(pybel.readfile('sdf',self.ligsdf))
        print('\n')
        for i,mol in enumerate(mols):
           ligname=mol.title
           if(len(ligname)==0): ligname='LIG'+str(i)

           molsdf=ligname+".sdf"
           with open(molsdf, 'w') as f:
                f.write(mol.write('sdf'))

           molpdb=ligname+".pdb"
           with open(molpdb, 'w') as f:
                f.write(mol.write('pdb'))

           pl_file=self.pdbcode+"_"+ligname+".pdb" 
           self.openmm_combine(molsdf,pl_file)

           
           rdkitchg,babelchg=comp_chg(molsdf)
           prdkitchg,pbabelchg=comp_chg(molpdb)
           
           chamber=amber_antechamber(molpdb,prdkitchg,ff='gaff2',chg_type='bcc',ligname='LIG')
           ante,mol2,logger=chamber.run_antechamber()       
           if(ante): ante_run='OK'
           else: ante_run="ERR"
                  
           print('Ligand             : %-15s'%(ligname))
           print('   out sdf         : %-15s'%(molsdf))
           print('   sdf_rdkit_chg   : %-.1f'%(rdkitchg))
           print('   sdf_babel_chg   : %-.1f'%(babelchg))
           print('   pdb_rdkit_chg   : %-.1f'%(prdkitchg))
           print('   pdb_babel_chg   : %-.1f'%(pbabelchg))
           print('   antechamber     : %-15s'%(ante_run))
           print('       in charge   : %-.1f'%(prdkitchg))
           print('   complex file    : %-15s'%(pl_file))

           
           if(ante_run=='OK'):
              nf1=os.path.join(self.dir_molsdf,molsdf)
              nf2=os.path.join(self.dir_complex,pl_file)
              nf3=os.path.join(self.dir_molpdb,molpdb)
              os.rename(molsdf,nf1)
              os.rename(pl_file,nf2)
              os.rename(molpdb,nf3)
           
              nf4=os.path.join(self.dir_ante,mol2)
              os.rename(mol2,nf4)
              nf4=os.path.join(self.dir_ante,logger)
              os.rename(logger,nf4)
           else:
              nf1=os.path.join(self.dir_err,molsdf)
              nf2=os.path.join(self.dir_err,pl_file)
              nf3=os.path.join(self.dir_err,molpdb)
              os.rename(molsdf,nf1)
              os.rename(pl_file,nf2)
              os.rename(molpdb,nf3)
           
              nf4=os.path.join(self.dir_err,mol2)
              os.rename(mol2,nf4)
              nf4=os.path.join(self.dir_err,logger)
              os.rename(logger,nf4)
                        
           #cp protein pdb under self.dir_prot
           destpdb=self.prot.split('.')[0].rstrip('_mod')+".pdb"
           destf=os.path.join(self.dir_prot,destpdb)
           shutil.copy2(self.prot,destf)
       
           #print(os.listdir(self.dir_err),len(os.listdir(self.dir_err)))            
        print('\n')

        dirs=[self.dir_prot,self.dir_molsdf,self.dir_molpdb,self.dir_complex,self.dir_ante]
                
        if(self.oldprot!=self.prot or len(self.hetpdb)!=0):
            if( not os.path.exists(self.dir_newpdb)): os.mkdir(self.dir_newpdb)
            
            dirs.append(self.dir_newpdb)
            
            if(self.oldprot!=self.prot):
               df=os.path.join(self.dir_newpdb,self.prot)
               os.rename(self.prot,df)
               
            if(len(self.hetpdb)!=0):
               for f in self.hetpdb:
                  df=os.path.join(self.dir_newpdb,f)
                  os.rename(f,df)            
        
        
        if(len(os.listdir(self.dir_err))==0): 
           os.rmdir(self.dir_err)
           err_dir=None
        else: 
           err_dir=self.dirr_err
          
        
        return dirs,err_dir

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
             self.savedir=self.parentdir     
             
         #this is if we have extra charge due to a coenzyme etc
         #that we cannot compute simply by apo-protein
         #and ligand sdf file
         if('add_chg' in config.keys()): self.add_chg=float(config['add_chg'])
         if('keep_het' in config.keys()): self.keep_het=config['keep_het']
         
         if('keep_wat' in config.keys()): 
            self.keep_wat=config['keep_wat']                                          

def run_combiner(config=None):


      if(config is None):
         print('Error: there is no settings file is provided with --config')
         sys.exit(-1)

      settings=calculation_settings() 
      settings.read_config(config)

               
      if(settings.keep_het is not None): hetatm=True
      else: hetatm=False

      if not os.path.exists(settings.savedir): 
          os.mkdir(settings.savedir)
            
      old_stdout = sys.stdout

      if(settings.logger_f is None): 
         settings.logger_f=settings.pdbfiles[0].split('.')[0]+"_combine.logger"
      
      combine_log = open(settings.logger_f,"w")
      sys.stdout = combine_log    

      #print settings for information
      print('SETTINGS:')
      print('  Working directory   : %s'%(os.getcwd()))
      print('  Input protein PDB   : %s'%(settings.pdbfiles[0]))
      print('  Input ligand SDF    : %s'%(settings.ligfiles[0]))
      print('  Keep HETATM entries : %s'%(str(hetatm)))
      if(hetatm):
         print('  HETATM entry        : %s'%(settings.keep_het))
      print('  Keep WAT entries    : %s'%(str(settings.keep_wat)))   
      print('\n')
      print("%s"%("="*80)) 
      
      combiner=combine_prot_lig(settings.pdbfiles[0],settings.ligfiles[0],
                                keep_hetatm=hetatm,
                                keep_wat=settings.keep_wat)
                                
      _odirs,errdir=combiner.generate_complex()

      print("%s"%("="*80)) 
      print("\n") 
      print('Protein PDB file under       : %s'%(_odirs[0]))
      shutil.move(_odirs[0], settings.savedir)
      print('Ligands SDF files under      : %s'%(_odirs[1]))
      shutil.move(_odirs[1], settings.savedir)
      print('Ligands PDB files under      : %s'%(_odirs[2]))
      shutil.move(_odirs[2], settings.savedir)
      print('Complex PDB files under      : %s'%(_odirs[3]))
      shutil.move(_odirs[3], settings.savedir)
      print('Antechamber outputs under    : %s'%(_odirs[4]))
      shutil.move(_odirs[4], settings.savedir)
      if(errdir is not None):
          print('Ligands causing errors under : %s'%(errdir))
          shutil.move(errdir, settings.savedir)
      if(len(_odirs)==6):
          print('Additional PDB outputs       : %s'%(_odirs[5]))
          shutil.move(_odirs[5], settings.savedir)
          
      print('\n')    

      print("%s"%("="*80))
      
      #print out suggestion
      print('SUGGESTION FURTHER CALCULATION SETUP:\n')
      print('If hetatm are kept in the pdb file')
      print('please make sure to give its charge as input\n')
      print('I also suggest to check final complex structures under %s'%(_odirs[3]))
      print('There might be cases when there is actually a clash between')
      print('ligand and protein/water/hetatm atoms.')
      print('In those cases, NNPs will either minimize the structure')
      print('to an incorrect conformation (e.g. proton transfers) or ')
      print('will not converge the minimization at all.')
      print('For these cases, I suggest an initial short minimizations')
      print('with MM force fields while applying restraints on backbone atoms')
      print('to remove the clashes.\n')
      print('Example YAML file\n')
      pwd=os.getcwd()
      print('pdbdir: %s'%(pwd+'/'+_odirs[3]))
      print('ligdir: %s'%(pwd+'/'+_odirs[1]))
      print('protdir: %s'%(pwd+'/'+_odirs[0]))
      print('ligpdbdir: %s'%(pwd+'/'+_odirs[2]))
      print('outdir: %s'%(pwd))
      print('model: %s %s'%("aimnet","#use AIMNET-2 model"))   
      print('ensemble: %s %s'%("False","#do not use ensemble of aimnet models (4 of them), use only model 0"))  
      print('calc_type: %s %s'%("sp","#single point calculations"))   
      print("add_chg: %s %s"%("-2.0","#charge of hetatm. must give value if hetatm is kept in protein"))     
      print("keep_het: %s %s"%("TLA","#hetatm entry that is kept in complex"))    
      print("keep_wat: %s %s"%("True","#hetatm entry that is kept in complex"))   
      print("Egas: %s %s"%("True","#perform SP wb97m gas calculation in addition to b97m cpcm calculation"))      
      print("json_out: %s"%("BACE_AIMNET_SP_cpcm_and_gas.json")) 

      print('\n')
      print("%s"%("="*80))
     
      sys.stdout = old_stdout
      combine_log.close()
      
      print("PLEASE CHECK LOG FILE %s"%(settings.logger_f))
      print("FOR RUN LOG AND INFORMATION OF CREATED DIRECTORIES")
      print('\n')
      
       





