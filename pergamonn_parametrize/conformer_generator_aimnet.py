from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Lipinski import RotatableBondSmarts
from rdkit.Chem import rdMolTransforms
from rdkit.Chem import rdForceFieldHelpers
from rdkit.Geometry import Point3D
import rdkit
from openbabel import pybel
import numpy as np
import os
import sys
import copy
import torch


import parmed 


from aimnet_models.get_calculators import get_calculator
from pergamonn_parametrize.perform_param_mm import get_mm_ener
#from pergamonn_parametrize.perform_param_mm import ff_options
#from pergamonn_parametrize.perform_param_mm import register_lig
from amber_openmm_tools.register_smallFF import get_small_ff
from amber_openmm_tools.openmm_aimnet import aimnet_mm 

from openff.toolkit import Molecule, Topology

class conformer_generator:

  def __init__(self,insdf,model_path,
                    degree_step=10,
                    in_torsion=None,
                    optimize=True,
                    fmax=1e-3,
                    mm_ff="gaff-2.11",
                    mm_opt_tol=0.01,
                    savedir=None):
                    
     self.insdf=insdf 
     self.model_path=model_path
     self.initsdf=[self.insdf]
     self.initpdb=[]
    
     #self.model=model
     #self.isensemble=isensemble
     #self.model_no=model_no
     #self.is_qbc=is_qbc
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
     
     
     if savedir is None: 
        self.savedir=os.path.join(os.getcwd(),'molfiles')
     else: 
        self.savedir=savedir #os.path.join(savedir,'molfiles')
        
     if not os.path.exists(self.savedir): os.mkdir(self.savedir)
     
     self.moldir=os.path.join(self.savedir,'mol_files')
     
     self.molnames=[]
 
     #self.calculator=calculator
     self.registered_ff=None
     self.charges=None #net charge
     self.partial_charges=[]


  def get_arrays(self):
  
    mols = list(pybel.readfile('sdf', self.insdf))        
    self.charges = np.array([mol.charge for mol in mols])     

    
    #if there are more than 1 molecule
    #save them separately
    if(len(mols)>1):
       self.initsdf=[]
       for mol in mols:
           mtitle=mol.title.replace(" ","_")
           molout=os.path.join(self.output_dir,mtitle+".sdf") 
           self.initsdf.append(molout)
           with open(molout, 'w') as f_out:
                f_out.write(mol.write('sdf'))       

            
  def parmed_sdf2pdb(self,sdf):  

    mol=parmed.load_file(sdf, structure=True) 
    pdb=sdf.split(".")[0]+".pdb"
    mol.save(pdb, overwrite=True)

    return pdb
    
  def sdf2pdb(self,sdf): 

      ligmol = Molecule.from_file(sdf)
      pdb=sdf.split(".")[0]+".pdb"
      Molecule.to_file(ligmol,pdb, file_format="PDB")
      
      return pdb

        
  def read_inp(self,sdf):
      suppl=Chem.SDMolSupplier(sdf,removeHs=False)
      molecules = [x for x in suppl if x is not None]
      return molecules[0]
      
   
     
  def generate_conformers(self,sdf,torsion,deg_step):
  
    mol=self.read_inp(sdf)
    molname=str(mol.GetProp("_Name")).replace(" ","_")      
      
    mols=[]
    files=[]
    a1=int(torsion[0])
    a2=int(torsion[1])
    a3=int(torsion[2])
    a4=int(torsion[3])

    degrees=[]
    
    for deg in range(-180, (180+int(deg_step)), int(deg_step)):

        rdMolTransforms.SetDihedralDeg(mol.GetConformer(0), int(a1), int(a2), int(a3), int(a4), deg)

        #when rotating, the bond distances get weird especially for H atoms
        #so perform min with MMFF
        mp = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
        ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(mol, mp)
        ff.MMFFAddTorsionConstraint(int(a1), int(a2), int(a3), int(a4), False, deg, deg, 1000.0,)
        AllChem.OptimizeMolecule(ff, maxIters=200)
        ff.Minimize(maxIts=1000) 
      
        _f=molname+'_dih_'+'_'.join([str(t) for t in torsion])+'_deg_'+str(deg)+'.sdf'
        fout=os.path.join(self.moldir, _f)
        AllChem.MolToMolFile(mol, fout)
        new_mol = copy.deepcopy(mol)
        
        #outpdb=self.sdf2pdb(fout) 
        #files.append(outpdb)
        #os.remove(fout)
        files.append(fout)
        
        mols.append(new_mol)
        
        degrees.append(deg)
   
    return mols,files,degrees      

                          
  def optimize_confs(self,sdf,torsion_indices,charge):
            
    maindict=dict()
    tor_positions=[]
    tor_topologies=[]
          
    registered_ffs=[]   
    for tindex,tor in enumerate(torsion_indices):
      
      print('Torsion = [%d,%d,%d,%d]\n'%(tor[0],tor[1],tor[2],tor[3]), file=sys.stdout , flush=True)
      
      deg_step=self.degree_step[tindex]
      
      confs,files,degrees=self.generate_conformers(sdf,tor,deg_step)
      
      tordir=str(tor[0])+"_"+str(tor[1])+"_"+str(tor[2])+"_"+str(tor[3])
      tors_dir=os.path.join(self.savedir,tordir)
      if not os.path.exists(tors_dir): os.mkdir(tors_dir)

      energies_aim=[]
      energies_mm=[]
      positions=[]
      topologies=[]
      
      minpdbs=[]
      _d1=dict()
      #for i,cmol in enumerate(confs):
      for i,inf in enumerate(files):

            #AIMNET
            aimnet_runner=aimnet_mm(inf,
                                    self.model_path,
                                    restrain_dihs=[tor],
                                    output_dir=None,
                                    charges=[charge],
                                    torval=degrees[i])
            
            _a,_b,_c,_d=aimnet_runner.run()
            
            minE=(float(str(_a[0]).split(' ')[0]))/627.51 
            outpdb=_b[0]
            minxyz=_c[0]
            topo= _d[0]
            
            minpdbs.append(outpdb)
            energies_aim.append(minE)
            positions.append(minxyz)
            topologies.append(topo)

            #first register MM FF since we dont need it multiple times
            if(self.registered_ff is None):
               self.registered_ff=get_small_ff(inf,self.mm_ff,chg_method='am1bcc')
      
            #MM 
            mm_calculator=get_mm_ener(minxyz,topo,tor,
                                      self.registered_ff,
                                      dihedral_potE="0",
                                      dict_params=None)
                                      
                                                                            
            Ekcal=mm_calculator.run()
            Emm=(float(str(Ekcal).split(' ')[0]))/627.51

            energies_mm.append(Emm)
            
            if(i==len(files)-1):
               minaim=np.min(np.array(energies_aim))
               minmm=np.min(np.array(energies_mm))
               relaim=(energies_aim-minaim)*627.51
               relmm=(energies_mm-minmm)*627.51

               for k,e in enumerate(relaim):
                   _d1[str(degrees[k])]={'Eaimnet':e,'Emm':relmm[k]}



      torstr=  str(tor[0])+'_'+str(tor[1])+'_'+str(tor[2])+'_'+str(tor[3])      
      maindict[torstr]=_d1
      
      tor_positions.append(positions)
      tor_topologies.append(topologies)
                
    return minpdbs,energies_aim,energies_mm,maindict,tor_positions,tor_topologies
      
  

      
  def run(self):
  
      self.get_arrays()
      #self.parmed_sdf2pdb()  
      ener_dict=dict()
      for i,insdf in enumerate(self.initsdf):          
          minpdbs,energies_aim,energies_mm,maindict,pos,top=self.optimize_confs(insdf,
                                                                        self.torsion_inputs,
                                                                        self.charges[i])
          
          ener_dict[insdf.split('/')[-1].split('.')[0]]=maindict

          
      return minpdbs,energies_aim,energies_mm,ener_dict,self.registered_ff,pos,top
           
             
          
  

     
     
     
      
    
    
