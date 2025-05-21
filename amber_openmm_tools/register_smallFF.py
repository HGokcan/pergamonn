from openmm import unit
from openmm.app import ForceField
from openmmforcefields.generators import GAFFTemplateGenerator

from openff.toolkit.topology import Molecule, Topology

import numpy as np

from amber_openmm_tools.get_aimnet_charges import get_aimnet_charges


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

def register_lig(inputf,
                 type_generator,
                 small_ff,
                 intype='pdb',
                 chgmethod='aimnet',
                 charges=None,
                 fmax=0.003,frms=0.002): 

    
    if(intype=='smi'):
       ligmol = Molecule.from_smiles(inputf)
       #need to convert to PDB for aimnet charges
    elif (intype=='sdf'):
       ligmol=Molecule.from_file(inputf,file_format='sdf')
       #need to convert to PDB for aimnet charges since we have done it before computing
       #for i,a in enumerate(ligmol.atoms): print(i,a)
       
    elif (intype=='pdb'):
       ligmol=Molecule.from_file(inputf,file_format='pdb')
       
    if(chgmethod=='aimnet'):
        print ("   Computing AIMNet2 charges for %s"%(inputf))
        
        charger=get_aimnet_charges(sdf_in=inputf,fmax=fmax,frms=frms)
        chgs=charger.run()[0]
        charges=np.asarray(chgs) * unit.elementary_charge
        ligmol.partial_charges = charges
        
    else:  
        ligmol.assign_partial_charges(partial_charge_method="am1bcc")

    # Teach OpenMM about the ligand molecule and force field
    ligand_generator = type_generator + "TemplateGenerator(forcefield=" + small_ff + ", molecules=[ligmol])"
    #print('ligand_generator',ligand_generator)
    type_generator_options = eval(ligand_generator)

    # Create an OpenMM ForceField object with AMBER ff14SB and TIP3P with compatible ions
    forcefield = ForceField('amber/protein.ff14SB.xml')

    # Register the  template generator
    forcefield.registerTemplateGenerator(type_generator_options.generator)

                  
    return forcefield 
       
              
def get_small_ff(ligand,
                 ligand_force_field,
                 chg_method='aimnet'):
    
        
    #get forcefield register and aimnet charges
    type_generator, small_ff,type_generator_options=ff_options(ligand_force_field)
    small_ff_options=[type_generator, small_ff,type_generator_options]
             
    forcefield=register_lig(ligand,
                            type_generator,
                            small_ff,
                            intype=ligand.split('.')[-1],
                            chgmethod=chg_method,
                            fmax=0.003,
                            frms=0.002)
                               
       
    return forcefield
       
       