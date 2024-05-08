import sys,os
from rdkit import Chem
from openbabel import pybel
import glob
import shutil

'''
##############################################################
#class to prep

#how to call
from ambertools_prep_lig import lig_amber_params

prepper = lig_amber_params(ligin,ligname=ligname)
Lfrcmod,Llib,Lmolfile=prepper.get_lig_params()

##############################################################
'''   
                  
class lig_amber_params:

    def __init__(self,ligsdf,chg=None,ff='gaff2',chg_type='bcc',
                 ligname=None,silent=True,clean=False,cofactor=False,
                 pdb2mol=False):
                 
        self.ligsdf = ligsdf
        self.lig_chg = chg  
        self.ligname = ligname
        
        self.ff=ff
        self.chtype=chg_type
        self.frcmod=ligsdf.split('.')[0]+'.frcmod'
        self.molfile=ligsdf.split('.')[0]+'.mol2'  
        self.liglib=ligsdf.split('.')[0]+'.lib' 
        self.logger=ligsdf.split('.')[0]+'.logger'  
        self.amber=False
        self.silent=silent
        self.clean=clean
        self.cofactor=cofactor
        self.pdb2mol=pdb2mol

    #compute total charge
    def get_chg(self):
        suppl = Chem.SDMolSupplier(self.ligsdf,removeHs=False)
        mol=[x for x in suppl][0]
        chg=float(Chem.GetFormalCharge(mol)) 
        self.lig_chg=chg

    #if input is pdb convert to sdf 
    def pdb2sdf(self):

       #for some reason reading pdb with pybel
       #then re-writing it
       #and reading with rdkit and writing sdf file
       #produced less errors for ligands
       #that are taken from PDB file
       
       ligsdf=self.ligsdf.split('.')[0]+".sdf"
   
       for molecule in pybel.readfile("pdb", self.ligsdf):
           with open(self.ligsdf, 'w') as f:
                f.write(molecule.write('pdb'))
            
       mol=Chem.MolFromPDBFile(self.ligsdf,removeHs=False)
             
       with Chem.SDWriter(ligsdf) as f:
            f.write(mol) 
    
       self.ligsdf=ligsdf
       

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
      
    def write_settings(self):

        
        print("Antechamber Settings: ", file=sys.stdout , flush=True)
        print("Input file   : %30s"%(self.ligsdf), file=sys.stdout , flush=True)
        print("Output file  : %30s"%(self.molfile), file=sys.stdout , flush=True)
        print("Charge type  : %30s"%(self.chtype), file=sys.stdout , flush=True)
        print("Total charge : %30s"%(str(self.lig_chg)), file=sys.stdout , flush=True) 
        print("FF type      : %30s"%(self.ff), file=sys.stdout , flush=True)   
        print("Ligand name  : %30s"%(self.ligname), file=sys.stdout , flush=True)  
        print("\n")
        #print("%s"%('-'*50)) 
        #print("\n")


    def run_parmchk2(self):
    
        cmd="parmchk2 -i "+self.molfile+" -f mol2 -o "+self.frcmod+" -s "+self.ff
        
        if(not self.silent): 
           print('Running parmchk2...')    
           print('  ',cmd,'\n')  
             
        os.system(cmd)                        
                        
    def run_antechamber(self):

        logger="antechamber.logger"
        if(not self.cofactor):
           cmd="antechamber -i "+self.ligsdf+" -fi sdf "
        else:
           cmd="antechamber -i "+self.ligsdf+" -fi pdb "
              
        cmd=cmd+"-o "+self.molfile+" -fo mol2 "
        cmd=cmd+"-c "+self.chtype+" -nc "+str(self.lig_chg)
        
        if(self.ligname is not None):
           cmd=cmd+" -rn "+self.ligname
           
        cdm=cmd+" -at "+self.ff
        cmd=cmd+" >> " + logger

        if(not self.silent):
           print('Running Antechamber...')     
           print('  ',cmd,'\n')
           
        os.system(cmd)  

        ante=True
        with open(logger, "r") as f1:
           lines1 = f1.readlines()    
        for l in lines1: 
            if('Fatal Error!' in l): 
               print('Error with antechamber for ligand %s'%(self.ligsdf)) 
               ante=False       
        
        if(ante):    
           self.run_parmchk2()   

        #clean
        pwd=os.getcwd()
        os.remove("ATOMTYPE.INF") 
        for f in glob.glob1(pwd,"ANTECHAMBER*"):
            os.remove(f)
        for f in glob.glob1(pwd,"sqm.*"):
            os.remove(f)
            
        if(self.clean): os.remove(logger)

        
        return ante    

    def leaping(self):
    
        tleapin='lig.leap'

        with open(tleapin, 'w') as f:
            if(self.ff=='gaff2'): 
               wl='source leaprc.gaff2'
            elif(self.ff=='gaff'):
               wl='source leaprc.gaff'
               
            f.write(wl+'\n')
            wl="loadamberparams "+self.frcmod
            f.write(wl+'\n')
            wl="ligand=loadmol2 "+self.molfile
            f.write(wl+'\n')
            f.write('check ligand \n')
            wl="saveoff ligand "+self.liglib
            f.write(wl+'\n')
            f.write("quit \n")

        cmd='tleap -f '+tleapin+" > leap.log"
                    
        if(not self.silent):    
           print('Running tleap...')
           print('  ',cmd,'\n')
           
        os.system(cmd) 

        os.remove(tleapin)
        os.remove("leap.log")

    def get_lig_params(self):
       
        self.check_ambertools()
        
        if(self.amber): 
           if(not self.cofactor):
              #make sure input is sdf
              itype=self.ligsdf.split('.')[1]
              if(itype=='pdb'): self.pdb2sdf()
           
              if(self.lig_chg is None):
                 #compute charge
                 self.get_chg()
            
           if(not self.pdb2mol):   
               self.write_settings()

           if(not self.silent and not self.pdb2mol): print("%s\n"%('-'*50)) 
        
           if(not self.pdb2mol):
              ante=self.run_antechamber()
           
              if(ante):
                 self.leaping()
        
              if(not self.silent):
                print("\n")
                print('Outputs... ')  
                print('   run settings : %30s'%(self.logger)) 
                print('   frcmod       : %30s'%(self.frcmod)) 
                print('   lib          : %30s'%(self.liglib))
                print('   molfile      : %30s'%(self.molfile))
                print("\n")
                print("%s\n"%('-'*50))

           else:
               #convert only to mol2 format
               self.molfile=self.ligsdf.split('.')[0]+'.mol2'
               cmd='cpptraj -p '+ self.ligsdf + ' -y ' + self.ligsdf +' -x '+ self.molfile   
               os.system(cmd)
                    
        if(not self.cofactor):
           if(itype=='pdb'): os.remove(self.ligsdf)
        
        if(not self.pdb2mol):
           return self.frcmod,self.liglib,self.molfile
        else:
           return self.molfile   
    







