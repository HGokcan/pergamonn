from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Lipinski import RotatableBondSmarts
from rdkit.Chem import rdMolTransforms
from rdkit.Chem import rdForceFieldHelpers
from rdkit.Geometry import Point3D
import rdkit

import numpy as np
import os
import sys
import copy
import torch

from ase import Atoms
from ase.constraints import FixInternals
import ase.units
from ase.optimize import LBFGS


from aimnet_models.get_calculators import get_calculator
from pergamonn_parametrize.perform_param_mm import perform_mm
from pergamonn_parametrize.perform_param_mm import ff_options
from pergamonn_parametrize.perform_param_mm import register_lig


class conformer_generator:

  def __init__(self,insdf,
                    degree_step=10,
                    in_torsion=None,
                    optimize=True,
                    fmax=1e-3,
                    model='wb97m',
                    calculator=None,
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
     
     self.torsion_inputs=in_torsion
     if(in_torsion is not None and type(degree_step)==int):
        ds=[degree_step for t in in_torsion]
        degree_step=ds
        
     self.degree_step=degree_step   
     
     self.ev2Eh=0.036749844
     self.mm_ff=mm_ff
     self.mm_opt_tol=mm_opt_tol        
     
     if savedir is None: self.savedir=os.path.join(os.getcwd(),'molfiles')
     else: self.savedir=savedir
     self.molnames=[]
     
     if not os.path.exists(self.savedir): os.mkdir(self.savedir)
     
     self.calculator=calculator
     self.registered_ff=[]
     self.partial_charges=[]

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
     
     
  def ase_lbfgs(self,atoms, steps=2000):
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
                              
      torlist=mm_minimizer.get_mm_torlist()
      
      return torlist[0]
      
      
  def get_torsions(self,mol):
  
      rotatable_bonds=mol.GetSubstructMatches(RotatableBondSmarts)
      
      ring_atoms=[]
      for ring in mol.GetRingInfo().AtomRings():
          ring_atoms.append(list(ring))    
       
          
      torsions=[]
                   
      for rbonds in rotatable_bonds:
          a1=rbonds[0]
          a2=rbonds[1]

          #neigbors 
          a1nbs=[a.GetIdx() for a in mol.GetAtomWithIdx(a1).GetNeighbors() if (a.GetIdx()!=a2  and a.GetSymbol()!='H')]
          a2nbs=[a.GetIdx() for a in mol.GetAtomWithIdx(a2).GetNeighbors() if (a.GetIdx()!=a1 and a.GetSymbol()!='H')]

          if(len(a1nbs)!=0 and len(a2nbs)!=0):
             #get only 1 
             x=a1nbs[0]
             y=a2nbs[0]
               
             torsion=[x,a1,a2,y]
             torsions.append(torsion)

      #in future when we want to fit 2 dihedral together
      
      connected_rotors=[]
      for i in range(len(torsions)-1): 
          t0=torsions[i]
          x=None
          for j in range(i+1,len(torsions)):
              t1=torsions[j]
              inter=list(set(t0).intersection(t1))
              if(len(inter)>2):
                  x=[t0,t1]
                  connected_rotors.append([i,j])

      unconnected_rotors=[i for i in range(len(torsions)) if i not in sum(connected_rotors, [])]  
          
      return torsions 
   
   
     
  def generate_conformers(self,mol,torsion,deg_step):
    mols=[]
    files=[]
    a1=int(torsion[0])
    a2=int(torsion[1])
    a3=int(torsion[2])
    a4=int(torsion[3])

    
    for deg in range(-180, (180+int(deg_step)), int(deg_step)):

        rdMolTransforms.SetDihedralDeg(mol.GetConformer(0), int(a1), int(a2), int(a3), int(a4), deg)

        #when rotating, the bond distances get weird especially for H atoms
        #so perform min with MMFF
        mp = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
        ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(mol, mp)
        ff.MMFFAddTorsionConstraint(int(a1), int(a2), int(a3), int(a4), False, deg, deg, 1000.0,)
        AllChem.OptimizeMolecule(ff, maxIters=200)
        ff.Minimize(maxIts=1000) 
      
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
            
    for tindex,tor in enumerate(torsion_indices):
      
      print('Torsion = [%d,%d,%d,%d]\n'%(tor[0],tor[1],tor[2],tor[3]), file=sys.stdout , flush=True)
      
      deg_step=self.degree_step[tindex]
      
      confs,files=self.generate_conformers(mol,tor,deg_step)
      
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

            asemol.set_calculator(calculator)
            self.ase_lbfgs(asemol)
            
            energies.append(calculator.get_potential_energy(asemol)*self.ev2Eh)
            
            self.update_rdkit_coord(asemol,cmol)
            new_confs.append(cmol)

            cmol.SetProp('aimnet_ener_eh',str(calculator.get_potential_energy(asemol)*self.ev2Eh))
            cmol.SetProp('dihedral',str(tor[0])+','+str(tor[1])+','+str(tor[2])+','+str(tor[3]))
            cmol.SetProp('dihedral_val',str(dih))
            moln=str(tor[0])+str(tor[1])+str(tor[2])+str(tor[3])+'_'+str(dih)
            cmol.SetProp('_Name',moln)

            fout=files[i].split('.')[0]+"_aim.sdf"
            
            sdfwriter=Chem.SDWriter(os.path.join(self.savedir, fout))
            sdfwriter.write(cmol)
            sdfwriter.close()

            tor_idx.append('_'.join([str(t) for t in tor]))
            
            #OPENMM
            mm_ener,mm_pos=self.minimize_mm(files[i].split('/')[-1],small_ff_options)
            mmener=[(float(str(e).split(' ')[0]))/627.51 for e in np.array(mm_ener)][0]

            mm_energies.append(mmener)

            wrtstr=' dihedral value = {:>7.1f}'.format(dih)+' | '+'Eaimnet = {:>7.6f}'.format(float(energies[-1]))+' | '+'Emm = {:>7.6f}'.format(mmener)
            print(wrtstr, file=sys.stdout , flush=True)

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
            os.rename(srcfile,destfile)
            
      if(tindex<len(torsion_indices)-1): print('%s\n'%("-"*80), file=sys.stdout , flush=True)                

    if(self.optimize):
       outs=[conformers_0,conformers_opt,conformer_energies,conformer_mm_energies,conformer_dihedrals,conformer_tor_idx,file_list]
       
    return outs,out_registered_ff
      
  

      
  def run(self):
  
      small_ff_options=[None,None,None]
      if(self.optimize): 
         #get_aimnet=get_calculator(model_name=self.model,
         #                          isensemble=self.isensemble,
         #                          model_no=self.model_no,
         #                          is_qbc=self.is_qbc)
         #                          
         #self.calculator=get_aimnet.run()
         
         #for openmm
         type_generator, small_ff,type_generator_options=ff_options(self.mm_ff)
         small_ff_options=[type_generator, small_ff,type_generator_options]
             
      molecules=self.read_inp()
      pdbfiles=[]
      outs=[]
      same_tors=[]
      for i,mol in enumerate(molecules):

          #optimize molecule with FF first
          mp = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
          ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(mol, mp)
          AllChem.OptimizeMolecule(ff, maxIters=200)
          ff.Minimize()
          
          if(self.optimize):
             smiles=Chem.MolToSmiles(mol)
             

             if(len(molecules)>1):
                with Chem.SDWriter('foo.sdf') as w:
                     w.write(mol)
                self.registered_ff=[register_lig('foo.sdf',type_generator,small_ff,intype='sdf')]
                os.remove('foo.sdf')
                """
                mname=mol.GetProp("_Name")
                mtitle=mname.replace(" ","_")
                _pout=mname+'.pdb'
                pdbfiles.append(_pout)
                AllChem.MolToPDBFile(mol,_pout)
                forcefield=register_lig(_pout,type_generator,small_ff,intype='pdb')
                self.registered_ff.append(forcefield)
                """
                
             else:
                """        
                mname=mol.GetProp("_Name")
                mtitle=mname.replace(" ","_")
                _pout=mname+'.pdb'
                pdbfiles.append(_pout)
                AllChem.MolToPDBFile(mol,_pout)     
                self.registered_ff=[register_lig(_pout,type_generator,small_ff,intype='pdb')]
                """ 
                #self.registered_ff=[register_lig(smiles,type_generator,small_ff,intype='smi')]
                self.registered_ff=[register_lig(self.insdf,type_generator,small_ff,intype='sdf')]
                
             #os.remove('foo.pdb')
             
          if(len(mol.GetProp("_Name"))!=0):
             self.molnames.append(mol.GetProp("_Name"))
          else:
             self.molnames.append(str(i))

          if(self.torsion_inputs is None):
              torsion_indices=self.get_torsions(mol)
              if(type(self.degree_step)==int):
                 ds=[self.degree_step for t in torsion_indices]
                 self.degree_step=ds
          else:
              torsion_indices=self.torsion_inputs
          
          torsion_with_symbols=[]
          for t in torsion_indices:
              tsym=[]
              for a in t:
                  s=mol.GetAtomWithIdx(a).GetSymbol()
                  tsym.append(s+str(a))
              twsym='-'.join(tsym)    
              torsion_with_symbols.append(twsym)  
                     
          _o,out_registered_ff=self.optimize_confs(mol,torsion_indices,small_ff_options)

          outs.append(_o)

     
      return outs,small_ff_options,out_registered_ff,torsion_with_symbols,pdbfiles
      
             
          
  

     
     
     
      
    
    
