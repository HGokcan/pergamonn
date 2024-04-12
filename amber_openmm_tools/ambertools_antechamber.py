import sys,os
from rdkit import Chem
from openbabel import pybel
import glob
import shutil

'''
##############################################################
#class to prep

#how to call
from prep_lig_for_md import lig_amber_params

ligin='cdk_lig.pdb'
prepper = lig_amber_params(ligin)
prepper.get_lig_params()

##############################################################
'''   
                  
class amber_antechamber:

    def __init__(self,ligsdf,chg,ff='gaff2',chg_type='bcc',ligname='LIG',clean=True):
        self.ligsdf = ligsdf
        self.lig_chg = chg
        self.ligname = ligname
        self.ff=ff
        self.chtype=chg_type
        self.logger=ligsdf.split('.')[0]+'.logger'
        self.molfile=ligsdf.split('.')[0]+'.mol2'   
        self.amber=False
        self.clean=clean



    #check if ambertools exists  
    def check_ambertools(self):
 
        ambertool=['antechamber']

        path1 = shutil.which(ambertool[0]) 

        if path1 is None:
            print('antechamber doesnt exists. please install ambertools\n')
        else:
            print("\n")
            print('Using...')
            print('antechamber : %s'%(path1))  
            print('\n')  
            self.amber=True


    #if input is pdb convert to sdf 
    def pdb2sdf(self):   
       ligsdf=self.ligsdf.split('.')[0]+"_new.sdf"
       
       for molecule in pybel.readfile("pdb", self.ligsdf):
           with open(ligsdf, 'w') as f:
                f.write(molecule.write('sdf'))
    
       self.ligsdf=ligsdf
       
             
    def write_settings(self):
        old_stdout = sys.stdout
        log_file = open(self.logger,"w")
        sys.stdout = log_file 
        
        print("Settings: ")
        print("Input file   : %30s"%(self.ligsdf))
        print("Output file  : %30s"%(self.molfile))
        print("Charge type  : %30s"%(self.chtype))
        #print("Total charge : %30s"%(str(self.lig_chg))) 
        print("FF type      : %30s"%(self.ff))   
        print("Ligand name  : %30s"%(self.ligname))  
        print("\n")
        print("%s"%('='*50)) 
        print("\n")

        sys.stdout = old_stdout
        log_file.close()   
                   
                        
    def run_antechamber(self):

        intype='sdf'
        if(self.ligsdf.split('.')[1]=='pdb'): 
           intype='pdb'
           self.pdb2sdf()
        
        lighead=self.ligsdf.split('.')[0].split('/')[-1]
        logger=lighead+"_antechamber.logger"
        
        cmd="antechamber -i "+self.ligsdf+" -fi sdf "
        cmd=cmd+"-o "+self.molfile+" -fo mol2 "
        cmd=cmd+"-c "+self.chtype+" -nc "+str(self.lig_chg)
        cmd=cmd+" -rn "+self.ligname+" -at "+self.ff
        cmd=cmd+" > " + logger

        print('Running Antechamber...')     

        os.system(cmd)  
              
        print('Antechamber logfile: %s'%(logger))     

        ante=True
        with open(logger, "r") as f1:
           lines1 = f1.readlines()    
        for l in lines1: 
            if('Fatal Error!' in l): 
               print('Error with antechamber for ligand %s'%(self.ligsdf)) 
               ante=False       
         
        #clean
        if(self.clean):
           pwd=os.getcwd()
           os.remove("ATOMTYPE.INF") 
           for f in glob.glob1(pwd,"ANTECHAMBER*"):
               os.remove(f)
           for f in glob.glob1(pwd,"sqm.*"):
               os.remove(f)
        

           os.remove(self.ligsdf)
        
        
        #return self.frcmod,self.liglib,self.molfile
        return ante,self.molfile,logger
    







