import os
import sys
import glob
import numpy as np
import math

from openbabel import pybel
from openbabel import openbabel

from rdkit import Chem

'''
HOW TO CALL:
from get_prot_in_box import get_prot_in_box

prot_selector=get_prot_in_box(ligand.sdf,prot.pdb,rcut)
prot_atoms_in_box=prot_selector.prot_in_box()



USING EVERY LIGAND IN THE SDF
MIN AND MAX X,Y,Z COORDINATES ARE DEFINED
IF WE PUT ALL LIGANDS INSIDE A CUBE
THE CORNERS OF THIS CUBE (LETS CALL IT LIGAND BOX)
ARE BASICALLY MIN AND MAX COORDINATES WE ARE GETTING.

THEN THE RCUT VALUES ARE ADDED TO THESE MIN AND MAX
XYZ VALUES TO DEFINE THE CORNERS OF THE NEW BOX 
WHICH WILL BASICALLY INCLUDE THE LIGAND BOX INSIDE OF IT.
LETS CALL THIS NEW BOX POCKET BOX

IF THE COORDINATE OF A PROTEIN ATOM
IS WITHIN THE POCKET BOX
THE RESIDUE OF THIS ATOM IS SELECTED.
BY DOING SO, WE SELET ALL THE ATOMS OF THIS 
RESIDUE SO NOT ONLY THE ATOM WE FOUND 
WITHIN THE POCKET BOX.

THIS PROCEDURE WILL BE FASTER
THAN COMPUTING DISTANCES BETWEEN EVERY ATOMS IN 
PROTEIN LIGAND COMPLEX 
TO FIND OUT RESIDUES IN THE CUTOFF DISTANCE 
(WHICH ALSO INVOLVES COMPLEX PREP PRIOR TO IT). 

IT WILL ALSO BE FASTER SINCE IT SHOULD BE DONE ONLY ONCE 
INSTEAD OF SEARCHING RESIDUES WITHIN CUTOFF FOR EVERY LIGAND 
ONE BY ONE.

THIS PROCEDURE WILL ALSO ENSURE THAT
WE MINIMIZE EXACTLY THE SAME PROTEIN RESIDUES
FOR EVERY LIGAND SINCE THE SELECTION DOESNT DEPEND
ON LIGAND RESIDUE DISTANCE

'''

def mols2lists(mols):
    coord = [[a.coords for a in mol.atoms] for mol in mols]
    charges = [mol.charge for mol in mols]

    numbers = [[a.atomicnum for a in mol.atoms] for mol in mols]
    return coord, numbers, charges

def prot2lists(prot):
    coord = [a.coords for a in prot.atoms] 
    anames=[]
    obmol=prot.OBMol
    
    residues=[r for r in pybel.ob.OBResidueIter(obmol)]
    resnames=[]
    resids=[]
    chains=[]
    
    for r in residues:
        anames.extend([r.GetAtomID(a).strip() for a in pybel.ob.OBResidueAtomIter(r)])
        resnames.extend([r.GetName() for a in pybel.ob.OBResidueAtomIter(r)])
        resids.extend([r.GetNum() for a in pybel.ob.OBResidueAtomIter(r)])
        chains.extend([r.GetChain() for a in pybel.ob.OBResidueAtomIter(r)])
        
    return coord,resnames,resids,anames,chains
        
class get_prot_in_box():
    def __init__(self,ligsdf,protpdb,rcut,
                      box_info_dict=dict(),
                      is_sphere=True,
                      extract=False,
                      keep_het='XXXX'):
    
       self.ligsdf=ligsdf
       self.protpdb=protpdb
       self.new_pdb=protpdb.split('.')[0]+"_clean.pdb"    #cleaned protpdb will be written in this
       self.rcut=float(rcut)
       self.edges=None
       self.atom_idx_in_box=[]
       self.atom_idx_out_box=[]
       self.res_idx_in_box=[]
       self.chain_idx_in_box=[]
       self.box_info_dict=box_info_dict
       self.is_sphere=is_sphere
       self.extract=extract
       self.keep_het=keep_het

    def box_edge(self):

       mols = list(pybel.readfile('sdf', self.ligsdf))
       coord, numbers, charges = mols2lists(mols)

       xx,yy,zz=[],[],[]
       for x in coord: xx.extend(np.array([c[0] for c in x]))
       for y in coord: yy.extend(np.array([c[1] for c in y]))
       for z in coord: zz.extend(np.array([c[2] for c in z]))

       xx=np.array(xx)
       yy=np.array(yy)
       zz=np.array(zz)   
       
       
       minvals=np.array([np.min(xx),np.min(yy),np.min(zz)])
       edge_min=minvals-self.rcut

       maxvals=np.array([np.max(xx),np.max(yy),np.max(zz)])   
       rcuts=np.array([self.rcut*int(math.copysign(1,x)) for x in maxvals])
       edge_max=maxvals+rcuts

       edge_ligs=np.array([edge_min[0],edge_max[0],edge_min[1],edge_max[1],edge_min[2],edge_max[2]])
       self.edges=edge_ligs

       return minvals,maxvals
       
    def clean_pdb(self):
    
        symbols=[]
        with open(self.protpdb, "r") as f1:
           lines1 = f1.readlines()   
           
        with open(self.new_pdb, "w") as fo: 
           for i,l in enumerate(lines1):  
               if('ATOM' in l or self.keep_het in l or 'TER' in l or 'END' in l):
                   if('TER' not in l and 'END' not in l):
                      symbols.append(l.strip('\n').split()[-1])
                   fo.write(l)

        #import shutil
        #df='CLEAN.pdb' 
        #shutil.copy(self.new_pdb,df)
           
        return symbols    
        
    '''
    #NEW
    '''
    def extract_substr(self):
    
        with open(self.new_pdb, "r") as f1:
           lines1 = f1.readlines()   
         
        os.remove(self.new_pdb)  
        resinbox=[str(i) for i in self.res_idx_in_box]  
        chain_in_box=[c.strip() for c in self.chain_idx_in_box]

        with open(self.new_pdb, "w") as fo: 
           for i,l in enumerate(lines1):  
               if('TER' not in l and 'END' not in l):
                  rno=l[22:27].strip()
                  chid=str(l[21].strip())
                  #ATOM      1  N   LYS A   0     -26.584  34.946 -29.438  1.00  0.00           N
                  if(rno in resinbox and chid in chain_in_box):  
                      fo.write(l)
                      
        #import shutil
        #df='SUB.pdb' 
        #shutil.copy(self.new_pdb,df)
                
    def res_selector(self,res_in_box,ch_in_box,chains,resids):
        
        # check cases when there is
        # single/two residues or when 
        #selected residue is bound to only 1 residue
        new_res=[]
        new_ch=[]
        
        
        for r in range(0,len(res_in_box)-1,1):
            prev_res=res_in_box[r]-1            
            next_res=res_in_box[r]+1
            
            
            if(prev_res in resids and next_res in resids):

               prev_ch=[ chains[i] for i,rr in enumerate(resids) if resids[i]==prev_res][0]
               next_ch=[ chains[i] for i,rr in enumerate(resids) if resids[i]==next_res][0]
               mychain=ch_in_box[r]
 
               if((prev_res not in res_in_box) and 
                  (next_res not in res_in_box)):
                  rnew=[]
                  chnew=[]

                  if(res_in_box[r]!=resids[0] and prev_ch==mychain):
                  
                     rnew.append(prev_res)
                     chnew.append(prev_ch)

                  if(res_in_box[r]!=resids[-1] and next_ch==mychain):
                     rnew.append(next_res)
                     chnew.append(next_ch)

                  new_res.extend(rnew)
                  new_ch.extend(chnew)
 
               if((prev_res not in res_in_box and next_res in res_in_box)):
                  if(prev_ch==mychain): 
                     new_res.append(prev_res)
                     new_ch.append(prev_ch)
               
               elif((prev_res in res_in_box and next_res not in res_in_box)):
                  if(next_ch==mychain): 
                     new_res.append(next_res)
                     new_ch.append(next_ch)
                

        res_in_box.extend(new_res)
        ch_in_box.extend(new_ch)

        
        new_res=[]
        new_ch=[]
        for r in range(1,len(res_in_box),1):
            space=res_in_box[r]-res_in_box[r-1]-1
            mychain=ch_in_box[r]
            
            if(0<space<=3):

              rnew=[]
              chnew=[]
              for i in range(1,space+1,1):
                  newres=res_in_box[r-1]+i
                  if(newres in resids):
                     newch=[ chains[i] for i,rr in enumerate(resids) if resids[i]==newres][0]
                     if(newch==mychain): 
                        rnew.append(newres)
                        chnew.append(newch)
                  
                     
                  
              new_res.extend(rnew)
              new_ch.extend(chnew)
              
        res_in_box.extend(new_res)  
        ch_in_box.extend(new_ch) 
 
        return res_in_box,ch_in_box


    def cap_with_H(self,pdbin,pdbout):     
                 
       molatoms=[]
       res=[]
       hanames=['H1','H2','H3']    
           
       #adding H atoms to CH of caps    
       for molecule in pybel.readfile("pdb",pdbin):   
           for i,atom in enumerate(molecule.atoms):
               
               molatoms.append(str(atom))              
               obres = atom.OBAtom.GetResidue()
               if(obres.GetName()!=self.keep_het):
                 aindex=atom.OBAtom.GetIndex()
                 a=atom.OBAtom.GetType()
                 b=atom.OBAtom.GetExplicitValence()
                 c=atom.OBAtom.GetTotalValence()

                 if((a=='C3' or a=='C2') and c==4 and b!=4):
                   len_0=len(list(molecule.atoms))
                   molecule.OBMol.AddHydrogens(atom.OBAtom)
                   len_1=len(list(molecule.atoms))
                   for ii in range(len_1-len_0):
                     res.append(obres)

                 elif(a=='N3' and c==3 and b!=3):
                   len_0=len(list(molecule.atoms))
                   molecule.OBMol.AddHydrogens(atom.OBAtom)
                   len_1=len(list(molecule.atoms))               
                   for ii in range(len_1-len_0):
                     res.append(obres)

           #----------------------------------------------------
           #find new added atoms and create arrays
           ctr=0
           for i,atom in enumerate(molecule.atoms): 
               if(str(atom) not in molatoms):                
                  atom.OBAtom.SetResidue(res[ctr])        
                  obres = atom.OBAtom.GetResidue()
                  obres.SetAtomID(atom.OBAtom,'H')
                  ctr=ctr+1
           #----------------------------------------------------                    
           #babel keeps new H atoms names empty so
           #write a temporary pdb
           tempf='tmp.pdb'                    
           output = pybel.Outputfile("pdb", tempf)
           output.write(molecule)
           output.close()

           #import shutil
           #df='TMP1.pdb' 
           #shutil.copy(tempf,df)
        
           mol = next(pybel.readfile('pdb', tempf))
           
           for obres in openbabel.OBResidueIter(mol.OBMol):
               for atom2 in openbabel.OBResidueAtomIter(obres):
                   if(len(obres.GetAtomID(atom2).strip())==0):
                      obres.SetAtomID(atom2,'H')
           
           #----------------------------------------------------
           """
           #write final pdb file           
           if (os.path.exists(tempf)): os.remove(tempf)                        
           if (os.path.exists(pdbout)): os.remove(pdbout)
           
           output = pybel.Outputfile("pdb", pdbout)
           output.write(mol)
           output.close()     
           """
           #write final pdb file           
           if (os.path.exists(tempf)): os.remove(tempf)                        
           if (os.path.exists(pdbout)): os.remove(pdbout)  
           
           output = pybel.Outputfile("pdb", tempf)
           output.write(mol)
           output.close()       
           #df='TMP2.pdb' 
           #shutil.copy(tempf,df)                       
           #----------------------------------------------------
           #write final pdb file with correct order 
           #we do because new H atoms are at the end of pdb file with babel 
           with open(tempf, "r") as f1:
               lines1 = f1.readlines()         
                       
           lines2=[] 
           for l in lines1:
              if(l[0:6].strip()=='ATOM' or l[0:6].strip()=='HETATM'):
                 lines2.append(l)
 
           rnum=[] 
           for l in lines2:
              rnum.append(l[22:27].strip())  

           done_list=[]
           wrt_idx=[]
           for i,r in enumerate(rnum):
               if(r not in done_list):
                  a=[i for i,e in enumerate(rnum) if e == r]
                  wrt_idx.extend(a)
               done_list.append(r)
           
           if (os.path.exists(tempf)): os.remove(tempf)
           if (os.path.exists(pdbout)): os.remove(pdbout)    
           
           """
           #check if HETATM is in PDB
           for l in lines2: 
              if(self.keep_het in l): 
                 het_in_box=True
           else:
              het_in_box=False
           """
                   
           with open(pdbout, "w") as fo:
              for i in wrt_idx:    
                  fo.write(lines2[i])
           #df='PDBOUT.pdb' 
           #shutil.copy(pdbout,df)
           
       return pdbout
                        
    '''
    #NEW END
    '''        
         
    def prot_in_box(self):
    
        
       backbones=['CA','C','N','O']
       symbols=self.clean_pdb()
       
       dkey=self.protpdb.split('.')[0].split('/')[-1].split('_protein')[0]

       out_atm=self.box_info_dict[dkey]['frozen_atoms']
       
       if(type(out_atm)!=list): 
          #if(not self.extract): 
          print("  Getting coordinate information for selection: ", file=sys.stdout , flush=True)
          p1,p2=self.box_edge() 
          #new part
          midp=(p1+p2)/2  
          Lbox=(p2-p1)
          #if(not self.extract): 
          print("     Coordinates of far-out corners for ligand box", file=sys.stdout , flush=True)
          print("      min(x,y,z)         : %8.3f, %8.3f, %8.3f"%(p1[0],p1[1],p1[2]), file=sys.stdout , flush=True)
          print("      max(x,y,z)         : %8.3f, %8.3f, %8.3f"%(p2[0],p2[1],p2[2]), file=sys.stdout , flush=True)                       
          print("      Mid point          : %8.3f, %8.3f, %8.3f"%(midp[0],midp[1],midp[2]), file=sys.stdout , flush=True) 
          #print("      Ligand box lengths : %8.3f, %8.3f, %8.3f"%(Lbox[0],Lbox[1],Lbox[2]), file=sys.stdout , flush=True)
          print("\n", file=sys.stdout , flush=True)
          prot = next(pybel.readfile('pdb', self.new_pdb))
          coord,resnames,resids,anames,chains = prot2lists(prot)
          coord=np.array(coord)
          
          #find atoms/residues within the defined box/sphere
          ressel=[]
          chainsel=[]
          if(not self.is_sphere):   #new
             p1_2=np.array([self.edges[0],self.edges[2],self.edges[4]])
             p2_2=np.array([self.edges[1],self.edges[3],self.edges[5]])
             Lbox=(p2_2-p1_2)
             #if(not self.extract): 
             print("     BOX SELECTION (far-out corners of ligand box +/- %-8.2f)\n"%(self.rcut), file=sys.stdout , flush=True)
             print("     Coordinates of far-out corners for POCKET BOX ", file=sys.stdout , flush=True)
             print("      min(x,y,z)         : %8.3f, %8.3f, %8.3f"%(self.edges[0],self.edges[2],self.edges[4]), file=sys.stdout , flush=True)
             print("      max(x,y,z)         : %8.3f, %8.3f, %8.3f"%(self.edges[1],self.edges[3],self.edges[5]), file=sys.stdout , flush=True)             
             #print("      Pocket box lengths : %8.3f, %8.3f, %8.3f"%(Lbox[0],Lbox[1],Lbox[2]), file=sys.stdout , flush=True)
             print("\n", file=sys.stdout , flush=True)
                 
             xx=np.array([c[0] for c in coord])
             yy=np.array([c[1] for c in coord])
             zz=np.array([c[2] for c in coord])

             print("  Selecting atoms within the POCKET BOX\n", file=sys.stdout , flush=True)  

             het_in_box=False
             for i,r in enumerate(resids):
                 if( (self.edges[0]<=xx[i]<=self.edges[1]) and
                     (self.edges[2]<=yy[i]<=self.edges[3]) and 
                     (self.edges[4]<=zz[i]<=self.edges[5])):
                      ressel.append(r)
                      chainsel.append(chains[i])
                      if(resnames[i]==self.keep_het): het_in_box=True

          else: 
          
             d_corners=math.dist(p1,p2)/2
             cutoff=self.rcut + d_corners #(np.max(Lbox)/2)
             print("     SPHERICAL SELECTION\n", file=sys.stdout , flush=True)
             print("      R_sphere(Rcut+Dmid): %8.2f"%(cutoff), file=sys.stdout , flush=True)
             print("         Rcut=%8.2f"%(self.rcut), file=sys.stdout , flush=True) 
             print("         Rmid=%8.2f distance between mid point and corners of ligand box\n"%(d_corners), file=sys.stdout , flush=True)

             print("  Finding atoms with distance to midpoint as r <= R_sphere\n", file=sys.stdout , flush=True)              
             in_sphere=np.array([math.dist(c,midp) for c in coord])  <= self.rcut + (np.max(Lbox)/2)
             ressel=[r for i,r in enumerate(resids) if in_sphere[i]]
             ressel_idx=[i for i,r in enumerate(resids) if in_sphere[i]]
             chainsel=[chains[i] for i,r in enumerate(chains) if in_sphere[i]]
             het_in_box=False
             ressel_names=[resnames[i] for i,r in enumerate(resids) if in_sphere[i]]
             if(self.keep_het in ressel_names): het_in_box=True
             
             
          rinbox=[ressel[0]]

          chinbox=[chainsel[0]]   
          for i in range(1,len(ressel)-1,1):
              r=ressel[i]
              ch=chainsel[i]
              if(r not in rinbox):
                 rinbox.append(r)
                 chinbox.append(ch)

          #res_in_box = sorted(list(set(ressel)))
          res_in_box=rinbox
          chain_in_box=chinbox
          
          
          if(self.extract):
             print("  Capping with H atoms\n", file=sys.stdout , flush=True)
             print("%s"%('-'*90), file=sys.stdout , flush=True)
             #fill with residue if the gap between 2 selected
             #residues <=3
             new_res_in_box,new_chain_in_box=self.res_selector(res_in_box,chain_in_box,chains,resids) #new
             
             #new_res_in_box=self.res_selector(ressel_idx,resids) #new
             self.res_idx_in_box=new_res_in_box
             self.chain_idx_in_box=new_chain_in_box
             
             #extract substructure 
             self.extract_substr()
             
             #cap the backbone C and N with H atom
             pdbout0=self.new_pdb.split('_clean')[0]+"_capped.pdb"
             pdbout=self.cap_with_H(self.new_pdb,pdbout0)
             if(os.path.exists(self.new_pdb)): os.remove(self.new_pdb)
             self.new_pdb=pdbout


             return self.new_pdb,het_in_box
             
                       
          else:
             self.res_idx_in_box=res_in_box
             self.chain_idx_in_box=chain_in_box
             
          wrt_str=str(','.join([ str(str(s)+'-'+str(chain_in_box[i])) for i,s in enumerate(res_in_box)]))
          
          print("      Selected residues : %s"%(wrt_str), file=sys.stdout , flush=True)
          inres=[]
          inch=[]
          for i,r in enumerate(resids):
              #if(r in res_in_box and anames[i] not in backbones):
              #    self.atom_idx_in_box.append(i-1)
              #else:
              #    self.atom_idx_out_box.append(i-1)     
              
              ch0=chains[i]
              
              if(r in res_in_box):
                chidx=int(float(res_in_box.index(r)))
                ch1=chain_in_box[chidx]
              
                if(anames[i] not in backbones and ch1==ch0):
                   self.atom_idx_in_box.append(i)
                   inres.append(r)
                   inch.append(ch1)
                      
                elif(anames[i] in backbones and ch1==ch0):    
                  #print(i,r,anames[i])   
                  self.atom_idx_out_box.append(i)

                else:
                  if(ch0 not in inch):
                    #print(i,r,anames[i])
                    self.atom_idx_out_box.append(i)

              else:
                #print(i,r,anames[i])
                self.atom_idx_out_box.append(i)    
          

          
          #fill out dictionary
          dkey=self.protpdb.split('.')[0].split('/')[-1].split('_protein')[0]
          self.box_info_dict[dkey]['frozen_atoms']=self.atom_idx_out_box
          self.box_info_dict[dkey]['free_atoms']=self.atom_idx_in_box
          self.box_info_dict[dkey]['free_residues']=self.res_idx_in_box
          
          #for xx in self.atom_idx_out_box:
          #    print(xx)
          
          print("      Free atoms       : %10d"%(len(self.atom_idx_in_box)), file=sys.stdout , flush=True) 
          print("      Constrained atoms: %10d\n"%(len(self.atom_idx_out_box)), file=sys.stdout , flush=True)  
           
       else:

          print("  Reading free and constrained atom information:", file=sys.stdout , flush=True)           
          dkey=self.protpdb.split('.')[0].split('/')[-1].split('_protein')[0]
          self.atom_idx_out_box=self.box_info_dict[dkey]['frozen_atoms']
          self.atom_idx_in_box=self.box_info_dict[dkey]['free_atoms']
          self.res_idx_in_box=self.box_info_dict[dkey]['free_residues']

          prot = next(pybel.readfile('pdb', self.new_pdb))
          coord,resnames,resids,anames,chains = prot2lists(prot)
          het_in_box=False
          if(self.keep_het in resnames): het_in_box=True
          
           
          print("      Free atoms       : %10d"%(len(self.atom_idx_in_box)), file=sys.stdout , flush=True) 
          print("      Constrained atoms: %10d\n"%(len(self.atom_idx_out_box)), file=sys.stdout , flush=True)    
   
       
       return self.atom_idx_in_box,self.atom_idx_out_box,self.new_pdb,symbols,self.res_idx_in_box
           
           
       
 






