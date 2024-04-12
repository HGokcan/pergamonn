from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Lipinski import RotatableBondSmarts
from rdkit.Chem import rdMolTransforms
from rdkit.Chem import rdForceFieldHelpers
from rdkit.Geometry import Point3D

import numpy as np
import os
import sys
import copy
import torch

from ase import Atoms
from ase.constraints import FixInternals
import ase.units
from ase.optimize import LBFGS


from aimnet_models.get_aimnet_calculators import get_calculator
from perform_mm import perform_mm
from perform_mm import ff_options
from perform_mm import register_lig


class conformer_generator:

  def __init__(self,insdf,
                    degree_step=10,
                    optimize=True,
                    fmax=1e-3,
                    model='wb97m',
                    isensemble=True,
                    model_no=0,
                    is_qbc=False,
                    mm_ff="gaff-2.11",
                    mm_opt_tol=0.01,
                    savedir=None):

     self.insdf=insdf 
     self.model=model
     self.isensemble=isensemble
     self.model_no=model_no
     self.is_qbc=is_qbc
     self.optimize=optimize
     self.fmax=fmax
     self.degree_step=degree_step
     self.ev2Eh=0.036749844
     self.mm_ff=mm_ff
     self.mm_opt_tol=mm_opt_tol
     
     if savedir is None: self.savedir=os.path.join(os.getcwd(),'molfiles')
     else: self.savedir=savedir
     self.molnames=[]
     
     if not os.path.exists(self.savedir): os.mkdir(self.savedir)
     
     self.calculator=None
     self.registered_ff=[]

  def rdkit2ase(self,molecule):
    rdkitcoord=np.empty((0,3),float)
    rdkitelem=[]
    anums=[]
    for i, atom in enumerate(molecule.GetAtoms()):
        positions = molecule.GetConformer().GetAtomPosition(i)
        coord = np.array([float(positions.x),float(positions.y),float(positions.z)], dtype=np.float64)
        rdkitcoord=np.vstack([rdkitcoord, coord])
        rdkitelem.append(atom.GetSymbol())
        anums.append(atom.GetAtomicNum())

    asemol=Atoms(positions=rdkitcoord, numbers=anums)
    return asemol     

  def mm_crd2rdkit(self,molecule,crd):
      for i, atom in enumerate(molecule.GetAtoms()):
          coords=crd[i]
          molecule.GetConformer().SetAtomPosition(i,Point3D(coords[0],coords[1],coords[2]))


  def update_rdkit_coord(self,atoms,rdkitmol):
    for i, atom in enumerate(rdkitmol.GetAtoms()):
      coords=atoms.positions[i]     
      rdkitmol.GetConformer().SetAtomPosition(i,Point3D(coords[0],coords[1],coords[2]))
     
     
  def ase_lbfgs(self,atoms, steps=1000):
    #with torch.jit.optimized_execution(False): #???
    opt = LBFGS(atoms, logfile='min.log')
    opt.run(fmax=self.fmax,steps=steps)       
    os.remove('min.log') 

  def read_inp(self):
      suppl=Chem.SDMolSupplier(self.insdf,removeHs=False)
      molecules = [x for x in suppl if x is not None]
      return molecules
      

  def get_mm_torsions(self,infile,small_ff_options):
      mm_minimizer=perform_mm(molfiles=[infile],
                              moldir=self.savedir,
                              force_field=self.mm_ff,
                              dihedral_potE="0",
                              force_const=1000,
                              opt_tol=self.mm_opt_tol,
                              outdir=self.savedir,
                              small_ff_options=small_ff_options,
                              registered_ff=self.registered_ff)
                              
      #mmener_kcal,mm_torsions,mm_pos=mm_minimizer.run()
      torlist=mm_minimizer.get_mm_torlist()
      
      return torlist[0]
      
  def get_torsions(self,mol,mm_tors):

    Nrotatable=0
    rot_atom_pairs = mol.GetSubstructMatches(RotatableBondSmarts)
    torsions=[]
    prev_tor=[]  

    #first define H containing torsions from mm_tors
    H_mm_tors=[]
    noH_mm_tors=[]
    for tor in mm_tors:
        x=[mol.GetAtomWithIdx(i).GetSymbol() for i in tor]
        if 'H' in x: 
           if(tor not in H_mm_tors): H_mm_tors.append(tor)
        else: 
           if(tor not in noH_mm_tors): noH_mm_tors.append(tor)
          
        
    print('H_mm_tors:',H_mm_tors)
    print('noH_mm_tors:',noH_mm_tors)
         
    for rbonds in rot_atom_pairs:
        a1=rbonds[0]
        a2=rbonds[1]
              
        a1nbs=mol.GetAtomWithIdx(a1).GetNeighbors()
        a2nbs=mol.GetAtomWithIdx(a2).GetNeighbors()
  
        for i in a1nbs:
            a1x=i.GetIdx()
            for j in a2nbs:
                a2x=j.GetIdx()          
                if(a1x!=a2 and a2x!=a1 and 
                  mol.GetAtomWithIdx(a1x).GetSymbol()!='H' and
                  mol.GetAtomWithIdx(a2x).GetSymbol()!='H' and
                  mol.GetAtomWithIdx(a1).GetSymbol()!='H' and
                  mol.GetAtomWithIdx(a2).GetSymbol()!='H' ):
   
                  tor=[a1x,a1,a2,a2x]
                  Nrotatable=Nrotatable+1
                  
                  #checking if terminal atoms 
                  #check if dihedrals are same  
                  #like A1-A2-C-O1 and A1-A2-C-O2
                  #if O1 and O2 are also terminal meaning have 1
                  #neighbor like carboxyl
                  #then do not add both of these dihedrals  
                  #and keep only the previous one  
                  t1=set(tor)  
                  t2=set(prev_tor)
                  diff1=list(t1-t2)
                  diff2=list(t2-t1)
                  is_different=True  
                  if(len(diff1)==1):
                      ind1=diff1[0]
                      ind2=diff2[0]
                      if(mol.GetAtomWithIdx(ind1).GetSymbol()==mol.GetAtomWithIdx(ind2).GetSymbol()):
                          dnb1=[nb.GetIdx() for nb in mol.GetAtomWithIdx(ind1).GetNeighbors()]
                          dnb2=[nb.GetIdx() for nb in mol.GetAtomWithIdx(ind2).GetNeighbors()]
                          if(len(dnb1)==1 and len(dnb2)>len(dnb1)):
                             #make sure if the one of them is bonded to a H
                             #take that one and disregard the other
                             torsions=[t for t in torsions if t!=prev_tor]
                             is_different=True
                             
                          elif(len(list(set(dnb1)-set(dnb2)))==0):
                              is_different=False

  
                  if(is_different):  
                     torsions.append(tor)
                                         
                  prev_tor=tor
   
    #make sure we do not have same dihedrals due to rings
    ring_atoms=[]
    for ring in mol.GetRingInfo().AtomRings():
        ring_atoms.append(list(ring))
    
    if(len(ring_atoms)!=0):
       same_dih=[] 
       for i in range(0,len(torsions)-2,1):
           tor0=torsions[i]
           t0=set(tor0)
           tor1=torsions[i+1:]
           for t in tor1:
               t1=set(t)
               diff0=list(t0-t1)
               diff1=list(t1-t0)
               if(len(diff0)==1 and len(diff1)==1):
                 for ring in ring_atoms:
                    if(diff0[0] in ring and diff1[0] in ring):
                       same_dih.append(t)    

       tors=[tor for tor in torsions if tor not in same_dih] 
       torsions=tors  

    #check if we couldnt find mm tors
    torc=[]
    torc2=[]
    for tor in noH_mm_tors:
        a2=tor[1]
        a3=tor[2]
        torc.append([a2,a3])
        #torc.append([a3,a2])
    for tor in torsions:
        a2=tor[1]
        a3=tor[2]
        torc2.append([a2,a3])
        torc2.append([a3,a2])
            
    for i,t in enumerate(torc):
        if(t not in torc2):
           print('tor dont exist: ',noH_mm_tors[i])
           print(torsions)
           #torsions.append(noH_mm_tors[i])
        
         
     
         
    return torsions       
        
           
  def get_torsions_0(self,mol):

    Nrotatable=0
    rot_atom_pairs = mol.GetSubstructMatches(RotatableBondSmarts)
    torsions=[]
    prev_tor=[]  

    same_tors=[]
    #print(rot_atom_pairs)     
    for rbonds in rot_atom_pairs:
        a1=rbonds[0]
        a2=rbonds[1]
              
        a1nbs=mol.GetAtomWithIdx(a1).GetNeighbors()
        a2nbs=mol.GetAtomWithIdx(a2).GetNeighbors()
        
        torh=[]
        for i in a1nbs:
            a1x=i.GetIdx()
            for j in a2nbs:
                a2x=j.GetIdx()  
                #print(a1x,a1,a2,a2x)        
                if(a1x!=a2 and a2x!=a1 and 
                  mol.GetAtomWithIdx(a1x).GetSymbol()!='H' and
                  mol.GetAtomWithIdx(a2x).GetSymbol()!='H' and
                  mol.GetAtomWithIdx(a1).GetSymbol()!='H' and
                  mol.GetAtomWithIdx(a2).GetSymbol()!='H' ):
   
                  tor=[a1x,a1,a2,a2x]
                  
                  Nrotatable=Nrotatable+1

                  
                  #checking if terminal atoms 
                  #check if dihedrals are same  
                  #like A1-A2-C-O1 and A1-A2-C-O2
                  #if O1 and O2 are also terminal meaning have 1
                  #neighbor like carboxyl
                  #then do not add both of these dihedrals  
                  #and keep only the previous one  
                  t1=set(tor)  
                  t2=set(prev_tor)
                  diff1=list(t1-t2)
                  diff2=list(t2-t1)
                  is_different=True  
                  if(len(diff1)==1):
                      ind1=diff1[0]
                      ind2=diff2[0]
                      if(mol.GetAtomWithIdx(ind1).GetSymbol()==mol.GetAtomWithIdx(ind2).GetSymbol()):
                          dnb1=[nb.GetIdx() for nb in mol.GetAtomWithIdx(ind1).GetNeighbors()]
                          dnb2=[nb.GetIdx() for nb in mol.GetAtomWithIdx(ind2).GetNeighbors()]

                          if(len(dnb1)==1 and len(dnb2)>len(dnb1)): # and ind2 not in prev_tor):
                             torsions=[t for t in torsions if t!=prev_tor]
                             #print(diff1,diff2) #[1] [0]
                             #print(dnb2)#[6, 15]
                             #1,6,0,15, 
                             if(mol.GetAtomWithIdx(diff1[0]).GetSymbol() == 'H' or
                                mol.GetAtomWithIdx(dnb2[1]).GetSymbol() == 'H'):
                                torh=[diff1[0],dnb2[0],diff2[0],dnb2[1]]
                                #print('torh',torh)

                             tor_pair=[prev_tor,tor]
                             same_tors.append(tor_pair)
                             is_different=True

                          elif(len(list(set(dnb1)-set(dnb2)))==0):
                              is_different=False
                              
  
                  if(is_different):  
                     torsions.append(tor)
                     if(len(torh)>0): torsions.append(torh)
                                         
                  prev_tor=tor
                  

    #make sure we do not have same dihedrals due to rings
    ring_atoms=[]
    for ring in mol.GetRingInfo().AtomRings():
        ring_atoms.append(list(ring))
    
    if(len(ring_atoms)!=0):
       same_dih=[] 
       for i in range(0,len(torsions)-2,1):
           tor0=torsions[i]
           t0=set(tor0)
           tor1=torsions[i+1:]
           for t in tor1:
               t1=set(t)
               diff0=list(t0-t1)
               diff1=list(t1-t0)
               if(len(diff0)==1 and len(diff1)==1):
                 for ring in ring_atoms:
                    if(diff0[0] in ring and diff1[0] in ring):
                       same_dih.append(t)    
                       tor_pair=[tor0,t]
                       same_tors.append(tor_pair)
       
       tors=[tor for tor in torsions if tor not in same_dih] 
       torsions=tors  
    
    #print('gen-0:',len(same_tors),same_tors)
    #print('TORS: ', torsions) 
         
    return torsions,same_tors       
     
  def generate_conformers(self,mol,torsion):
    mols=[]
    files=[]
    a1=int(torsion[0])
    a2=int(torsion[1])
    a3=int(torsion[2])
    a4=int(torsion[3])
    for deg in range(-180, (180+int(self.degree_step)), int(self.degree_step)):

        rdMolTransforms.SetDihedralDeg(mol.GetConformer(0), int(a1), int(a2), int(a3), int(a4), deg)

        #when rotating, the bond distances get weird especially for H atoms
        #so perform min with MMFF
        mp = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
        ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(mol, mp)
        ff.MMFFAddTorsionConstraint(int(a1), int(a2), int(a3), int(a4), False, deg, deg, 1000.0,)
        AllChem.OptimizeMolecule(ff, maxIters=200)
        #ff.Minimize(maxIts=1000) # I dont know why they also do this
      
        fout=self.molnames[-1]+'_dih_'+'_'.join([str(t) for t in torsion])+'_deg_'+str(deg)+'.sdf'
        files.append(fout)
        
        AllChem.MolToMolFile(mol, (os.path.join(self.savedir, fout)))
        new_mol = copy.deepcopy(mol)
        mols.append(new_mol)
   
    return mols,files      

  def minimize_mm(self,infile,small_ff_options):
      mm_minimizer=perform_mm(molfiles=[infile],
                              moldir=self.savedir,
                              force_field=self.mm_ff,
                              dihedral_potE="0",
                              force_const=1000,
                              opt_tol=self.mm_opt_tol,
                              outdir=self.savedir,
                              small_ff_options=small_ff_options,
                              registered_ff=self.registered_ff)
                              
      mmener_kcal,mm_torsions,mm_pos=mm_minimizer.run()
      
      return mmener_kcal,mm_pos
                          
  def optimize_confs(self,mol,torsion_indices,small_ff_options):
  
    conformers_0=[]
    conformers_opt=[]
    conformer_energies=[]
    conformer_mm_energies=[]
    conformer_dihedrals=[]
    conformer_tor_idx=[]

    file_list=[]
    out_registered_ff=[]
    outs=[]

            
    for tor in torsion_indices:
    
      confs,files=self.generate_conformers(mol,tor)
      
      tordir=str(tor[0])+"_"+str(tor[1])+"_"+str(tor[2])+"_"+str(tor[3])
      tors_dir=os.path.join(self.savedir,tordir)
      if not os.path.exists(tors_dir): os.mkdir(tors_dir)
      
      if(not self.optimize):
         outs.append(confs)

      else:

        
        energies=[]
        mm_energies=[]
        dihedrals=[]
        old_confs=[]
        new_confs=[]
        tor_idx=[]
        flist=[]
        regff=[]
        
        move_f=[]
        main_f=[]
        
        for i,cmol in enumerate(confs):

            #AIMNET
            cmol_old=copy.deepcopy(cmol)
            old_confs.append(cmol_old)
            
            chg=Chem.GetFormalCharge(cmol)
            asemol=self.rdkit2ase(cmol)
            
            calculator=self.calculator
            
            calculator.do_reset()
            calculator.set_charge(chg)
 
            molfname=files[i].split('/')[-1].split('.sdf')[0]
            dih=deg=float(molfname.split('_')[-1])
            dihedrals.append(dih)
            
            dihedral = [asemol.get_dihedral(*tor), tor] #angle = 2 * np.pi - angle
            c = FixInternals(dihedrals_deg=[dihedral])
            asemol.set_constraint(c)
            
            print('Running AIMNET torsion=[%d,%d,%d,%d], dih=%.2f'%(tor[0],tor[1],tor[2],tor[3],dih))
            asemol.set_calculator(calculator)
            self.ase_lbfgs(asemol)
            
            energies.append(calculator.get_potential_energy(asemol)*self.ev2Eh)
            
            
            self.update_rdkit_coord(asemol,cmol)
            new_confs.append(cmol)
            
            fout=files[i].split('.')[0]+"_aim.sdf"
            AllChem.MolToMolFile(cmol, (os.path.join(self.savedir, fout)))

            tor_idx.append('_'.join([str(t) for t in tor]))
            
            #OPENMM
            mm_ener,mm_pos=self.minimize_mm(files[i].split('/')[-1],small_ff_options)
            #kJ/mol --> kcal/mol --> hartrees
            mmener=[(float(str(e).split(' ')[0])*0.239006)/627.51 for e in np.array(mm_ener)][0]
            mm_energies.append(mmener)
            
            #this doesnt work due to topology :(
            #cmol_mm=copy.deepcopy(cmol_old)
            #self.mm_crd2rdkit(cmol_mm,mm_pos)
            #fout=files[i].split('.')[0]+"_mm.sdf"
            #AllChem.MolToMolFile(cmol_mm, (os.path.join(self.savedir, fout))) 
            flist.append(files[i].split('/')[-1])
            regff.append(self.registered_ff)

            #move files
            
            fname=files[i].split('/')[-1].split(".sdf")[0]
            aimfile=fname+"_aim.sdf"
            mmfile=fname+"_mm.pdb"
            move_f.append(aimfile)
            move_f.append(mmfile)


        conformers_0.append(old_confs)
        conformers_opt.append(new_confs)
              
        conformer_energies.append(energies)
        conformer_mm_energies.append(mm_energies)
        conformer_dihedrals.append(dihedrals)
        conformer_tor_idx.append(tor_idx)
        
        file_list.append(flist)
        out_registered_ff.append(regff)


        for f in move_f:
            srcfile=os.path.join(self.savedir,f)
            destfile=os.path.join(tors_dir,f)
            #print(f)
            os.rename(srcfile,destfile)
                

    if(self.optimize):
       outs=[conformers_0,conformers_opt,conformer_energies,conformer_mm_energies,conformer_dihedrals,conformer_tor_idx,file_list]
       
    return outs,out_registered_ff
      
  

      
  def run(self):
  
      small_ff_options=[None,None,None]
      if(self.optimize): 
         get_aimnet=get_calculator(model_name=self.model,
                                   isensemble=self.isensemble,
                                   model_no=self.model_no,
                                   is_qbc=self.is_qbc)
                                   
         self.calculator=get_aimnet.run()
         
         #for openmm
         type_generator, small_ff,type_generator_options=ff_options(self.mm_ff)
         small_ff_options=[type_generator, small_ff,type_generator_options]
             
      molecules=self.read_inp()
      
      outs=[]
      same_tors=[]
      for i,mol in enumerate(molecules):

          if(self.optimize):
             
             #smi=Chem.MolToSmiles(mol)
             #self.registered_ff=[register_lig(smi,type_generator,small_ff)]
             with Chem.SDWriter('foo.sdf') as w:
                  w.write(mol)
             self.registered_ff=[register_lig('foo.sdf',type_generator,small_ff)]
             print(self.registered_ff[0])
             os.remove('foo.sdf')
             
             
          if(len(mol.GetProp("_Name"))!=0):
             self.molnames.append(mol.GetProp("_Name"))
          else:
             self.molnames.append(str(i))
                
          #mm_torlist=self.get_mm_torsions(self.insdf,small_ff_options)  
          #torsion_indices=self.get_torsions(mol,mm_torlist)
              
          torsion_indices,same_torsions=self.get_torsions_0(mol)
          
          _o,out_registered_ff=self.optimize_confs(mol,torsion_indices,small_ff_options)
          
          #outs=[conformers_0,conformers_opt,conformer_energies,
          #      conformer_mm_energies,conformer_dihedrals,conformer_tor_idx,files]
          outs.append(_o)
          
          #print('gen: ',len(same_torsions),same_torsions)
          same_tors.append(same_torsions)
        
      return outs,small_ff_options,out_registered_ff,same_tors
             
             
          
  

     
     
     
      
    
    
