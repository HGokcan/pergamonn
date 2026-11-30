import os,sys
from pathlib import Path
import numpy as np

import copy

from ase import Atoms
from ase.constraints import FixInternals

from rdkit import Chem
from rdkit.Chem.Lipinski import RotatableBondSmarts
from rdkit.Geometry import Point3D


from pergamonn_utilities.ase_optimizers import ase_optimizer
from pergamonn_utilities.get_unique_conformers import get_valid_mols
from pergamonn_utilities.units import EV2HARTREE
# rotatable torsions: restraints.rdkit_torsions (default) or omega_torsions.get_oe_rotors
# (OpenEye, rotor_source: 'openeye'); both imported only when all torsions are restrained
####

class perform_restrained_minimization():

    def __init__(self, in_config=None):
    
       self.config=in_config
       self.fmax = 0.003
       # largest number of LBFGS steps per molecule; the caller gives max_iter * opt_steps
       # of the settings (in_config['max_steps']), 15000 if it does not
       self.max_steps = 15000
       self.ase_optimizer = 'lbfgs'             # lbfgs | bfgs (pergamonn_utilities.ase_optimizers)
       self.epsilon=1.e-7
       self.keep_aselogs=True
       self.bound_dir=os.getcwd()+'/restrain_min_aselogs/'
       
       self.insdf=None
       self.outsdf=None
       self.calculator=None
       self.nnp='aimnet'

       self.fix_angles=False
       self.fix_bonds=False  
       self.fix_torsions=True 
       self.fix_all_torsions=True
                 
       
       self.input_mol=None
       self.rotor_dict=None
       self.nrot_dict=None
                         
    def get_tors(self,mol,getHydrogen=False):

       Nrotatable=0
       torsions=[]
       rot_atom_pairs = mol.GetSubstructMatches(RotatableBondSmarts)
      
       for rbonds in rot_atom_pairs:
           a1=rbonds[0]
           a2=rbonds[1]
                 
           a1nbs=mol.GetAtomWithIdx(a1).GetNeighbors()
           a2nbs=mol.GetAtomWithIdx(a2).GetNeighbors()
           
           prev_tor=[]   
           for i in a1nbs:
               a1x=i.GetIdx()
               for j in a2nbs:
                   a2x=j.GetIdx()
                   
                   if(getHydrogen):
                     
                      if(a1x!=a2 and a2x!=a1):
      
                         tor=[a1x,a1,a2,a2x]
                         Nrotatable=Nrotatable+1
                      
                         if(len(set(tor) & set(prev_tor))<3):
                            torsions.append(tor)
                                            
                         prev_tor=tor
                   else:                    
                      if(a1x!=a2 and a2x!=a1 and 
                         mol.GetAtomWithIdx(a1x).GetSymbol()!='H' and
                         mol.GetAtomWithIdx(a2x).GetSymbol()!='H' and
                         mol.GetAtomWithIdx(a1).GetSymbol()!='H' and
                         mol.GetAtomWithIdx(a2).GetSymbol()!='H' ):
      
                         tor=[a1x,a1,a2,a2x]
      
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
                          
       return Nrotatable,torsions
 
    def compute_torsion(self,A,B,C,D):

       norm=np.linalg.norm
       #vectors
       BA=B-A #vector formed by a2-a1
       BC=B-C #vector formed by a2-a3
       CD=D-C #vector formed by a4-a3
  
       BA/=norm(BA) #vector/norm
       BC/=norm(BC)
       CD/=norm(CD)
  
       N1=np.cross(BA,BC)
       N2=np.cross(BC,CD)
       M=np.cross(N1,BC)
  
       DotP1=np.dot(N1,N2)
       DotP2=np.dot(M,N2)
       theta=180.0/np.pi*np.arctan2(DotP2,DotP1)

       return theta

    def set_ase_constrains(self,aseatoms,fatoms=None):

        out_fix_indices=[]
        out_fix_values=[]
        fixing_vals=[]
        
        coord=aseatoms.get_positions()
        
        if(fatoms is not None):
           for i in range(len(fatoms)):
               fix_idx=fatoms[i] 
               out_fix_indices.append(fix_idx)
               #[ [targetvalue1, [index0, index1, index3]], 
               #  [targetvalue2, [index4, index5, index6]], ...  ] 
               if(self.fix_torsions):

                  dihedral = [aseatoms.get_dihedral(*fix_idx), fix_idx]
                  
                  fixing_vals.append(dihedral)
                  out_fix_values.append(dihedral[0])
                  
               if(self.fix_angles):
                  angle = [aseatoms.get_angle(*fix_idx), fix_idx]
                  fixing_vals.append(angle)
                  out_fix_values.append(angle[0])

               if(self.fix_bonds):
                  bond = [aseatoms.get_distance(*fix_idx), fix_idx]
                  fixing_vals.append(bond)
                  out_fix_values.append(bond[0])

        if(self.fix_torsions):        
           c = FixInternals(dihedrals_deg=fixing_vals,epsilon=self.epsilon)
           aseatoms.set_constraint(c)
        elif(self.fix_angles):       
           c = FixInternals(angles_deg=fixing_vals,epsilon=self.epsilon)
           aseatoms.set_constraint(c)
        elif(self.fix_bonds):       
           c = FixInternals(bonds=fixing_vals,epsilon=self.epsilon)
           aseatoms.set_constraint(c)
                                                                         
        return out_fix_indices, out_fix_values, aseatoms        
        
    def update_rdkit_coord(self,atoms,rdkitmol):
       for i, atom in enumerate(rdkitmol.GetAtoms()):
         coords=atoms.positions[i]     
         rdkitmol.GetConformer().SetAtomPosition(i,Point3D(coords[0],coords[1],coords[2]))
         positions = rdkitmol.GetConformer().GetAtomPosition(i)       
               
    def rdkit2ase(self,molecule):
       rdkitcoord=np.empty((0,3),float)
       rdkitelem=[]
       for i, atom in enumerate(molecule.GetAtoms()):
           positions = molecule.GetConformer().GetAtomPosition(i)
           coord = np.array([float(positions.x),float(positions.y),float(positions.z)], dtype=np.float64)
           rdkitcoord=np.vstack([rdkitcoord, coord])
           rdkitelem.append(atom.GetSymbol())
    
       asemol=None
       asemol=Atoms(rdkitelem)
       asemol.set_positions(rdkitcoord)
       return asemol

    def ase_minimize(self,fname,atoms,charge,minlogfile):
       """ASE minimization of one molecule with the constraints already set on `atoms`.

       The optimizer is LBFGS or BFGS, from the ase_optimizer setting."""

       minoutxyz=str(fname)+"_min.xyz"

       if(self.nnp=='aimnet'):
          self.calculator.do_reset()   
          self.calculator.set_charge(float(charge))   

       atoms.set_calculator(self.calculator) 
       Optimizer, _ = ase_optimizer(self.ase_optimizer)
       opt = Optimizer(atoms,logfile=minlogfile) 
       opt.run(fmax=self.fmax,steps=self.max_steps)

       return atoms
           
    def minimize(self,mol,ligid,ch):

       coords=[mol.GetConformer().GetAtomPosition(i) for i,atom in enumerate(mol.GetAtoms())] 

       if(self.fix_torsions and not self.fix_all_torsions):
          restrain_indices=self.config['restrain_dih']
       elif(self.fix_all_torsions):       
          if(self.rotor_dict is None):
             Nrotatable,restrain_indices=self.get_tors(mol,getHydrogen=False)
          else:
             Nrotatable=self.nrot_dict[mol.GetProp('_Name')]
             restrain_indices=self.rotor_dict[mol.GetProp('_Name')]
              
          
       elif(self.fix_angles): restrain_indices=self.config['restrain_ang']
       elif(self.fix_bonds):  restrain_indices=self.config['restrain_bond']

       asemol=None
       start_asemol=None
       start_asemol=self.rdkit2ase(mol)
       asemol=copy.copy(start_asemol)
        
       attempting=True
       attempts=0
       maxattempt=7
       minlog=self.bound_dir+'/'+ligid+"_min.ase.log"
       mol_err=False

       if(len(restrain_indices)!=0):

          out_indices,out_values,asemol=self.set_ase_constrains(asemol,fatoms=restrain_indices)

          while attempts < maxattempt: 
            attempting=True #update it for next try
            
            try:
              moltry=self.ase_minimize(ligid,asemol,ch,minlog)     
                                                                      
            except Exception:
              attempts+=1
              self.epsilon=self.epsilon*10
              asemol=copy.copy(start_asemol)
              out_indices,out_values,asemol=self.set_ase_constrains(asemol,fatoms=restrain_indices)

              
              attempting=False 
              
            else:
              attempts=maxattempt


            if(attempting): 
               asemol=copy.copy(moltry) 

          if(not attempting):
              mol_err=True    

  
          restrain_indices=out_indices
          restrain_values=out_values      
                 
       #if there is no rotatable bond
       else:
          restrain_values=[np.nan]
          try:            
             moltry=self.ase_minimize(ligid,asemol,ch,minlog)
             asemol=copy.copy(moltry)
          except Exception:
             mol_err=True  
             asemol=copy.copy(start_asemol)
                  
       outputs=[asemol,restrain_indices,restrain_values,minlog,self.epsilon,mol_err,attempting]

       return outputs 
                  
    def run(self):
    
       min_dict=dict()
       minimized_mols=[]
                               
       if(self.config is None):
       
          print('PROVIDE CONFIG DICTIONARY CONTAINING AT LEAST INPUT SDF AND CALCULATOR',file=sys.stdout , flush=True)
          sys.exit(-1)
          
       else:   
          self.workdir=self.config['workdir']
          
          if('input_mol' in self.config):
              self.input_mol=self.config['input_mol']
              
          elif('in_sdf' in self.config):
             self.insdf=self.config['in_sdf']
             if(not os.path.exists(self.insdf)):
                print('ERROR: cant locate %s'%(self.insdf),file=sys.stdout , flush=True)
                sys.exit(-1)
          else:
             print('ERROR: config dictionary doesnt involve input_mol or in_sdf',file=sys.stdout , flush=True)
             sys.exit(-1)
             
          self.calculator=self.config['calculator']
          if('nnp' in self.config.keys()): self.nnp=self.config['nnp']          
          
          if('fmax' in self.config.keys()): self.fmax=float(self.config['fmax'])
          if('max_steps' in self.config.keys()): self.max_steps=int(self.config['max_steps'])
          if('ase_optimizer' in self.config.keys()): self.ase_optimizer=self.config['ase_optimizer']
          if('epsilon' in self.config.keys()): self.epsilon=float(self.config['epsilon'])
          if('keep_aselogs' in self.config.keys()): self.keep_aselogs=self.config['keep_aselogs']
          if('bound_dir' in self.config.keys()): 
              self.bound_dir=self.config['bound_dir']  
              os.makedirs(self.bound_dir, exist_ok=True)
 
          if('outsdf' in self.config.keys()): 
              self.outsdf=self.config['outsdf']
          else: 
             self.outsdf=os.path.join(self.bound_dir, Path(self.insdf).stem+"_restrained_min.sdf")
 
          if('restrain_dih' in self.config):
              if(self.config['restrain_dih'] is not None): 
                 mykeys=['constrained_dih','constrained_dih_values']
                 self.fix_all_torsions=False 
          elif('restrain_ang' in self.config):
              if(self.config['restrain_ang'] is not None): 
                 mykeys=['constrained_ang','constrained_ang_values']
                 self.fix_angles=True
                 self.fix_torsions=False
                 self.fix_all_torsions=False
          elif('restrain_bond' in self.config):
              if(self.config['restrain_bond'] is not None): 
                 mykeys=['constrained_bond','constrained_bond_values']
                 self.fix_bonds=True
                 self.fix_torsions=False
                 self.fix_all_torsions=False
          else:   
              mykeys=['constrained_dih','constrained_dih_values'] 
              self.fix_all_torsions=True 
           
          if(self.insdf is not None):                    
             suppl=Chem.SDMolSupplier(self.insdf,removeHs=False)
             bound_mols = [x for x in suppl] 
             # rotatable torsions are needed only when all of them are restrained.
             # rotor_source 'rdkit' (default): restraints.rdkit_torsions, the same
             # torsions as the batched engine; 'openeye': omega_torsions (needs a licence)
             if(self.fix_all_torsions):
                if(self.config.get('rotor_source','rdkit')=='openeye'):
                   from pergamonn_opt_tools.omega_torsions import get_oe_rotors
                   self.nrot_dict,self.rotor_dict=get_oe_rotors(self.insdf)
                else:
                   from pergamonn_opt_tools.restraints import rdkit_torsions
                   self.rotor_dict={m.GetProp('_Name'): rdkit_torsions(m) for m in bound_mols if m is not None}
                   self.nrot_dict={k: len(v) for k, v in self.rotor_dict.items()}
          else:
             bound_mols=[self.input_mol] 
             
             
          invalid_mols=[]
          invalid_mol_names=[]
          error_in_run=[]
          
          #save original epsilon value
          original_epsilon=self.epsilon  
          
          for i,mol in enumerate(bound_mols):
          
             if(mol is not None):
             
                self.epsilon=original_epsilon
                
                ligid=mol.GetProp('_Name')
                #print('start epsilon:',ligid,self.epsilon)
                #print('\n')
                #print('START: ',ligid,'epsilon=',self.epsilon)
                
                wrt_str=('Restrained minimization for %s'%(ligid))
                #print('Running restrained minimization for : %s'%(ligid))
                
                ch=Chem.rdmolops.GetFormalCharge(mol)
                          
                _outs=self.minimize(mol,ligid,ch)

                minatoms=_outs[0]
                restrain_indices=_outs[1]
                restrain_values=_outs[2]
                minlog=_outs[3]
                epsilon=_outs[4]
                is_giving_err=_outs[5]
                
                if(not is_giving_err): 
                   self.update_rdkit_coord(_outs[0],mol)

                   # Check validity
                   mol_filter=get_valid_mols([mol])
                   valid_mol=mol_filter.run()
                
                   if(len(valid_mol)==1): 
                      mol.SetProp("is_valid",'YES')     
                      iam_valid=True          
                   else:
                      mol.SetProp("is_valid",'NO')
                      invalid_mols.append(mol)  
                      invalid_mol_names.append(ligid)
                      iam_valid=False
                      wrt_str=wrt_str+(' - minimized conformer has structural problem(s)')
                
                   if(iam_valid):               
                      current_dict=dict()
                
                      current_dict['charge']=float(ch)
                      mol.SetProp("charge",f'{ch}')

                      current_dict[mykeys[0]]=_outs[1] #torsions
                      mol.SetProp(mykeys[0],f'{_outs[1]}')
                
                      current_dict[mykeys[1]]=_outs[2] # theta
                      mol.SetProp(mykeys[1],f'{_outs[2]}')
                
                      current_dict['constrain_epsilon']=_outs[4] #epsilon
                      mol.SetProp("constrain_epsilon",f'{_outs[4]}')
                                                
                      if(os.path.exists(_outs[3])):

                         with open(_outs[3]) as f:
                             iline=f.readlines()[-1].split()
                             spenergy=float(iline[3].strip('*'))* EV2HARTREE
                             flast=float(iline[4])
                       
                         current_dict['bound_final_fmax_eV/A']=flast
                         current_dict['bound_energy_hartree']=spenergy
                         mol.SetProp("bound_final_fmax_eV/A",f'{flast}')
                         mol.SetProp("bound_energy_hartree",f'{spenergy}')
                         wrt_str=wrt_str+(' - final epsion=%s'%(str("{:.7f}".format(self.epsilon))))
                         
                         
                      else:
                         wrt_str=wrt_str+(' - cannot locate ase log file')
                         error_in_run.append(mol)

                      #print(wrt_str)
                   
                      if(mol not in error_in_run):
                         if(flast<=self.fmax and flast!=0.0):           
                            mol.SetProp("constrained_min_success",'YES')
                            current_dict['constrained_min_success']=True
                   
                         else:              
                            mol.SetProp("constrained_min_success",'NO')
                            current_dict['constrained_min_success']=False

               
                         current_dict['inchikey']=Chem.inchi.MolToInchiKey(mol)
                   
                   
                         min_dict[ligid]=current_dict
                         minimized_mols.append(mol)

                if(is_giving_err): 
                   if(_outs[6]):
                      wrt_str=wrt_str+(' - Error in run.')
                   else:
                      wrt_str=wrt_str+('- Error in run. Reached over max attemt (6) to minimize with restrains...') 
                        
                   error_in_run.append(mol)                 
                   
                if(not self.keep_aselogs and _outs[3] is not None): 
                   if(os.path.exists(_outs[3])): os.remove(_outs[3])
              
                print(wrt_str,file=sys.stdout , flush=True)

       #write out minimized mols
       if(len(minimized_mols)>0):
          with Chem.SDWriter(self.outsdf) as f:
             for mol in minimized_mols:
                f.write(mol)
         
       error_mol_names=[]     
       #write out runs with error
       if(len(error_in_run)>0):
          err_out=os.path.splitext(self.outsdf)[0]+'_error_in_run.sdf'
          with Chem.SDWriter(err_out) as f:
             for mol in error_in_run:
                  f.write(mol)
                  error_mol_names.append(mol.GetProp('_Name'))
                                   
       #write out invalid mols
       if(len(invalid_mols)>0):
          inval_out=os.path.splitext(self.outsdf)[0]+'_invalid_results.sdf'
          with Chem.SDWriter(inval_out) as f:
             for mol in invalid_mols:
                  error_mol_names.append(mol.GetProp('_Name'))
                  f.write(mol)
     
              
                                  
       return min_dict,minimized_mols,error_mol_names
       
    
