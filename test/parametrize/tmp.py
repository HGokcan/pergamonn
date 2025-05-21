import os,sys
from openff.toolkit import Molecule, Topology
from openmm.app import Modeller

sdf='chalcone.sdf'
ligmol = Molecule.from_file(sdf)
ligtop = ligmol.to_topology()
modeller = Modeller(ligtop.to_openmm(), ligtop.get_positions().to_openmm())


#Topology.to_file('myfile2.pdb', modeller.positions(), file_format="PDB")       
from openff.interchange import Interchange
empty_interchange = Interchange()
       

"""
Molecule.to_file(ligmol,'myfile.pdb', file_format="PDB")


Topology.to_file('myfile2.pdb', ligtop.get_positions(), file_format="PDB")
"""
