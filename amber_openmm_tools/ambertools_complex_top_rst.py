import sys,os
from rdkit import Chem
from openbabel import pybel
import glob
import shutil
from parmed.tools import addPDB,parmout
from parmed.amber import AmberParm

'''
##############################################################
#use tleap to generate topology and restart files

#how to call
from ambertools_complex_top_rst import complex_amber_params

#orig_pdb: original complex pdb
PL_prepper=complex_amber_params(orig_pdb,Ppdb,
                                Lfrcmod,Llib,
                                Lmolfile,lname=ligname)
      
Ctop,Crst,Cpdb=PL_prepper.get_complex_top_rst()

##############################################################
'''   
                  
class complex_amber_params:
   
    '''
    def __init__(self,complex_pdb,Ppdb,lfrcmod,llib,lmol2,hetfiles=None,
                      pff='ff14SB',lff='gaff2',lname='L',
                      silent=True,clean=True):

   '''
    def __init__(self,Ppdb,lfrcmod,llib,lmol2,ssbonds=None,
                      hetfiles=None,
                      pff='ff14SB',lff='gaff2',lname='LIG',
                      silent=True,clean=True):
                         
        #self.complex_pdb = complex_pdb
        
        self.Ppdb = Ppdb
        self.pff=pff
        self.lff=lff
        self.lfrcmod=lfrcmod
        self.llib=llib
        self.lmol2=lmol2
        self.ss_bonds=ssbonds #ssbond_amber {'159': '363', '221': '386', '273': '323'}
        
        self.hetfiles=hetfiles
        

        #fhead=complex_pdb.split('.')[0]
        fhead=Ppdb.split('.')[0]
                
        if(lname!=''):
           midname=lname+'_'   
        else:
          midname=lname
                   
        self.ctop=fhead+'_'+midname+'complex.top'
        self.crst=fhead+'_'+midname+'complex.inpcrd'  
        self.cpdb=fhead+'_'+lname+'complex.pdb'        
        
        self.leaplog=fhead+'_'+midname+'complex.leaplog' 
        self.logger=fhead+'_'+midname+'complex.logger'      
        
        self.amber=False
        self.silent=silent
        self.clean=clean


    #check if ambertools exists  
    def check_ambertools(self):

        path1 = shutil.which('tleap') 

        if path1 is None:
            print('tleap doesnt exists. please install ambertools\n')
            sys.exit(-1)
        else:
            if(not self.silent):
               print("\n")
               print('Using...')
               print('tleap       : %s'%(path1))  
               print('\n')  
            self.amber=True
      
    def write_settings(self):
        old_stdout = sys.stdout
        log_file = open(self.logger,"w")
        sys.stdout = log_file 
        
        print("Settings: ")
        print("Protein PDB                : %30s"%(self.Ppdb))
        print("Ligand MOL2                : %30s"%(self.lmol2))
        print("Topology   (.top) file     : %30s"%(self.ctop))
        print("Coordinate (.inpcrd) file  : %30s"%(self.crst))
        print("Complex pdb file           : %30s"%(self.cpdb))
        print("Protein forcefield         : %30s"%(self.pff))   
        print("Ligand forcefield          : %30s"%(self.lff))
        print("tleap log file             : %30s"%(self.leaplog))  
        print("\n")
        print("%s"%('='*50)) 
        print("\n")

        sys.stdout = old_stdout
        log_file.close()   
        
        
    def leaping(self):
    
        tleapin='complex.leap'
        
        if(self.pff=='ff14SB') : 
           if(self.hetfiles is not None):
              if(len(self.hetfiles)==1):
                 srcf=os.path.join(os.path.dirname(__file__),'tleap_ff14sb_het.leap') 
              elif(len(self.hetfiles)==2):
                 srcf=os.path.join(os.path.dirname(__file__),'tleap_ff14sb_2het.leap') 
                                
           else:
              srcf=os.path.join(os.path.dirname(__file__),'tleap_ff14sb.leap')              

        elif(self.pff=='ff19SB') : 
           if(self.hetfiles is not None):
              if(len(self.hetfiles)==1):
                 srcf=os.path.join(os.path.dirname(__file__),'tleap_ff19sb_het.leap') 
              elif(len(self.hetfiles)==2):
                 srcf=os.path.join(os.path.dirname(__file__),'tleap_ff19sb_2het.leap')  
                 
           else:
              srcf=os.path.join(os.path.dirname(__file__),'tleap_ff19sb.leap')    
                                  
        #shutil.copy2(srcf,tleapin)
        # Read source leap in file
        with open(srcf, 'r') as tfile:
              tdata = tfile.read()

        # Replace the target string
        tdata = tdata.replace('PROTEINPDB', self.Ppdb)
        tdata = tdata.replace('LIGFRCMOD', self.lfrcmod)
        tdata = tdata.replace('LIGLIB', self.llib)
        tdata = tdata.replace('LIGMOLFILE', self.lmol2)
        tdata = tdata.replace('COMPLEXTOP', self.ctop)
        tdata = tdata.replace('COMPLEXRST', self.crst)        

        
        if(self.hetfiles is not None):
           hetfiles=self.hetfiles[0]
           tdata = tdata.replace('HETFRCMOD1', hetfiles[0])
           tdata = tdata.replace('HETLIB1', hetfiles[1])
           tdata = tdata.replace('HETMOLFILE1', hetfiles[2])
           if(len(self.hetfiles)==2):
             hetfiles=self.hetfiles[1]
             tdata = tdata.replace('HETFRCMOD2', hetfiles[0])
             tdata = tdata.replace('HETLIB2', hetfiles[1])
             tdata = tdata.replace('HETMOLFILE2', hetfiles[2])
                                
         
        # Write tleapin file
        with open(tleapin, 'w') as tfile:
            tfile.write(tdata)              

 
        cmd='tleap -f '+tleapin+" > "+self.leaplog
        
        if(not self.silent):
           print('Running tleap...')
           print('  ',cmd,'\n')
           
        os.system(cmd) 

        #amber by default adds OXT at terminal if 
        #there is no cap so I am not parming at the moment
        #after I add the capping code I can check this again
        #if(not self.silent): 
        #   print('Parming...')          
        #self.parm_the_top()
        
        """
        cmd='ambpdb -p '+self.ctop+" -c "+self.crst+" > "+self.cpdb

        if(not self.silent): 
          print('Running ambpdb...')
          print('  ',cmd,'\n')
          
        os.system(cmd) 
        
        """

        os.remove("leap.log")
        if(self.clean):
           os.remove(tleapin)
           os.remove(self.leaplog)

    
    def get_complex_top_rst(self):


        self.check_ambertools()
        if(self.amber):               
           self.write_settings()
        
           if(not self.silent): 
              print("%s\n"%('-'*50)) 

           self.leaping()
           

           if(not self.silent):         
              print("\n")
              print('Outputs... ')  
              print("   Topology   (.top)  file     : %30s"%(self.ctop))
              print("   Coordinate (.inpcrd)  file  : %30s"%(self.crst))
              #print("   PDB genetated with ambpdb   : %30s"%(self.cpdb))   
              print("   tleap log file              : %30s"%(self.leaplog)) 
              print("\n")
              print("%s\n"%('-'*50))
        
           if(self.clean): os.remove(self.logger)
        
        
        return self.ctop,self.crst 
        #,self.cpdb

    








