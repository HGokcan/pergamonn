import openmm
import parmed
from openff.toolkit.topology import Molecule, Topology
from rdkit import Chem
from rdkit.Chem import AllChem
from openmm import app, unit
from openmmforcefields.generators import GAFFTemplateGenerator
from openmm.app import ForceField
from openmm.app import PDBFile
from openmmforcefields.generators import SystemGenerator

from parmed.tools.checkvalidity import check_validity
from parmed.tools.exceptions import WarningList


import os,sys
import numpy as np
from get_aimnet_charges import get_aimnet_charges

def ff_options(force_field):
     small_ff_options = ['gaff-1.4', 'gaff-1.8', 'gaff-1.81', 'gaff-2.1', 'gaff-2.11', 'smirnoff99Frosst-1.1.0', 'smirnoff99Frosst-1.0.0', 'smirnoff99Frosst-1.0.9', 'smirnoff99Frosst-1.0.1', 
                         'smirnoff99Frosst-1.0.6', 'smirnoff99Frosst-1.0.5', 'smirnoff99Frosst-1.0.7', 'smirnoff99Frosst-1.0.8', 'smirnoff99Frosst-1.0.2', 'smirnoff99Frosst-1.0.4', 
                         'smirnoff99Frosst-1.0.3', 'openff-1.0.0-RC1', 'openff-1.0.1', 'openff-1.3.1-alpha.1', 'openff-1.0.0', 'openff-1.2.0', 'openff-2.0.0-rc.2', 'openff-2.0.0-rc.1', 
                         'openff-2.0.0', 'openff-1.1.0', 'openff-1.3.1', 'openff-1.1.1', 'openff-1.0.0-RC2', 'openff-1.3.0', 'openff-1.2.1']

     type_generator_options = ('GAFF', 'GAFF', 'GAFF', 'GAFF', 'GAFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF',
                            'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF')

     small_ff_include = ["'gaff-1.4'", "'gaff-1.8'", "'gaff-1.81'", "'gaff-2.1'", "'gaff-2.11'", "'smirnoff99Frosst-1.1.0'", "'smirnoff99Frosst-1.0.0'", "'smirnoff99Frosst-1.0.9'", "'smirnoff99Frosst-1.0.1'", 
                         "'smirnoff99Frosst-1.0.6'", "'smirnoff99Frosst-1.0.5'", "'smirnoff99Frosst-1.0.7'", "'smirnoff99Frosst-1.0.8'", "'smirnoff99Frosst-1.0.2'", "'smirnoff99Frosst-1.0.4'", 
                         "'smirnoff99Frosst-1.0.3'", "'openff-1.0.0-RC1'", "'openff-1.0.1'", "'openff-1.3.1-alpha.1'", "'openff-1.0.0'", "'openff-1.2.0'", "'openff-2.0.0-rc.2'", "'openff-2.0.0-rc.1'", 
                         "'openff-2.0.0'", "'openff-1.1.0'", "'openff-1.3.1'", "'openff-1.1.1'", "'openff-1.0.0-RC2'", "'openff-1.3.0'", "'openff-1.2.1'"]

     small_ff_id = small_ff_options.index(force_field)
     type_generator = type_generator_options[small_ff_id]
     small_ff = small_ff_include[small_ff_id]
    
     return type_generator, small_ff, type_generator_options
     
def register_lig(inputf,type_generator,small_ff,intype='pdb'): 

    
    if(intype=='smi'):
       molecule = Molecule.from_smiles(inputf)
       #need to convert to PDB for aimnet charges
    elif (intype=='sdf'):
       molecule=Molecule.from_file(inputf,file_format='sdf')

    elif (intype=='pdb'):
       molecule=Molecule.from_file(inputf,file_format='pdb')
       
    chrg_method=get_aimnet_charges(inputf,fmax=0.3,frms=0.2)
    partial_charges=chrg_method.run()
    molchg=np.asarray(partial_charges[0]) * unit.elementary_charge
    
    molecule.partial_charges = molchg         

    #for i,a in enumerate(molecule.atoms): 
    #    print(a.atomic_number,a.partial_charge,partial_charges[0][i],molchg[i])
        
    #molecule.assign_partial_charges(partial_charge_method="am1bcc")
       
    # Teach OpenMM about the ligand molecule and force field
    #ligand_generator = type_generator + "TemplateGenerator(forcefield=" + small_ff + ", molecules=[molecule])"
    ligand_generator = type_generator + "TemplateGenerator(forcefield=" + small_ff + ", molecules=molecule)"
    #print(ligand_generator)
    
    type_generator_options = eval(ligand_generator)

    # Create an OpenMM ForceField object with AMBER ff14SB and TIP3P with compatible ions
    forcefield = ForceField('amber/protein.ff14SB.xml', 'amber/tip3p_standard.xml', 'amber/tip3p_HFE_multivalent.xml')

    # Register the  template generator
    forcefield.registerTemplateGenerator(type_generator_options.generator)

                  
    return forcefield,partial_charges[0] 
    
             
def get_smiles(molfile):
    suppl=Chem.SDMolSupplier(molfile,removeHs=False)
    mol = [x for x in suppl][0] 
    smi=None
    if mol is not None:
       smi=Chem.MolToSmiles(mol)
       
    return smi,mol   

def get_liglib(mol2f,frcmodf):

    import subprocess as sp
    libf=frcmodf.split('.')[0]+".lib"
    t="source leaprc.gaff2 \n"
    t=t+"loadamberparams "+frcmodf+" \n"
    t=t+"ligand= loadmol2 "+mol2f+" \n"
    t=t+"check ligand \n"
    t=t+"saveoff ligand "+libf+" \n"
    t=t+"quit \n"
    
    in_file = open("tleap.in", 'w')
    in_file.write(t)
    in_file.close()
    p = sp.call('tleap -s -f tleap.in > tleap.log', shell=True)
    
    if(os.path.exists("leap.log")): os.remove('leap.log')
    if(os.path.exists("tleap.log")): os.remove('tleap.log')
    if(os.path.exists("tleap.in")): os.remove('tleap.in')
       
    
#mydihs=[11,12,13,14]
    
fhead="ligand1"
infile=fhead+".sdf"
ligand_force_field="gaff-2.11"

lig_pdbfile=fhead+".pdb"
lig_top =fhead+'.prmtop'
lig_rst =fhead+'.rst7'
lig_mol2=fhead+'.mol2'
lig_frcmod=fhead+'.frcmod'

lig_outs=[lig_top,lig_rst,lig_mol2,lig_pdbfile,lig_frcmod]
for f in lig_outs: 
    if(os.path.exists(f)): os.remove(f)


"""
 PARAMETRIZED LIGAND WITH AIMNET CHARGES
"""
smiles,mol=get_smiles(infile)
AllChem.MolToPDBFile(mol,lig_pdbfile)


#get forcefield register and aimnet charges
type_generator, small_ff,type_generator_options=ff_options(ligand_force_field)
small_ff_options=[type_generator, small_ff,type_generator_options]
forcefield,charges=register_lig(lig_pdbfile,type_generator,small_ff,intype='pdb')

#read pdb to openmm
lig_pdb = PDBFile(lig_pdbfile)
#create system with forcefield
lig_system = forcefield.createSystem(lig_pdb.topology)
#create structure for parmed
parmed_structure = parmed.openmm.load_topology(lig_pdb.topology, lig_system, lig_pdb.positions, condense_atom_types=False)

#save amber topology, rst and mol2 files
parmed_structure.save(lig_top, overwrite=True)
parmed_structure.save(lig_rst, overwrite=True)
parmed_structure.save(lig_mol2, overwrite=True)

#load topology & rst and check it, 
#we will need to do it for frcmod
p = parmed.load_file(lig_top,lig_rst)

warning_log = WarningList(empty_msg=('%s looks OK to me!' % p))
check_validity(p, sys.stdout)
warning_log.dump(sys.stdout)

#save frcmod
parmed.tools.writeFrcmod(p, lig_frcmod).execute()
get_liglib(lig_mol2,lig_frcmod)

#params=parmed.tools.listParms(p)
