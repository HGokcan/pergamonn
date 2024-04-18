from openeye import oechem
import copy

def get_oe_rotors(insdf,get_ring=True):

    ifs = oechem.oemolistream()
    ifs.open(insdf)
    rotor_dict=dict()
    nrot_dict=dict()
    
    for mol in ifs.GetOEMols():
        dihedrals=[]
        rot_bond_3=[]
        oechem.OEFindRingAtomsAndBonds(mol)
        
        nrots = oechem.OECount(mol, oechem.OEIsRotor())
        nrot_dict[mol.GetTitle()]=nrots 
        
        if(get_ring):
           #if we do not want rings to change conformation
           #we need to get their dihedrals too
           ring_bonds=[] 
           for atom in mol.GetAtoms():
              if(atom.IsInRing() and not atom.IsAromatic()):
                #print(atom.GetIdx())
                a1=atom
                nbors=[nbor.GetIdx() for nbor in a1.GetAtoms() if nbor.IsInRing()]
                nbor_atoms=[nbor for nbor in a1.GetAtoms() if nbor.IsInRing()]
                for a2 in nbor_atoms:
                    nbors2=[nbor.GetIdx() for nbor in a2.GetAtoms() if nbor.IsInRing() and nbor!=a1]
                    nbors2_atoms=[nbor for nbor in a2.GetAtoms() if nbor.IsInRing() and nbor!=a1]
                    for a3 in nbors2_atoms:
                        nbors3=[nbor.GetIdx() for nbor in a3.GetAtoms() if nbor.IsInRing() and nbor!=a2]
                        #print(a1.GetIdx(),a2.GetIdx(),nbors2[0],nbors3[0])
                        rd=[a1.GetIdx(),a2.GetIdx(),nbors2[0],nbors3[0]]
                        rb1=[a2.GetIdx(),nbors2[0]]
                        rb2=[nbors2[0],a2.GetIdx()]
                        if(rb1 not in ring_bonds or rb2 not in ring_bonds):
                            ring_bonds.append(rb1)
                            ring_bonds.append(rb2)
                            dihedrals.append(rd)
                                    
        for bond in mol.GetBonds():
            if(bond.IsRotor()): 
                a1i=bond.GetBgnIdx()
                a2i=bond.GetEndIdx()
                a1=bond.GetBgn()
                a2=bond.GetEnd()                
                for nbor in a1.GetAtoms():
                    if(nbor.GetIdx() !=a2i): 
                        d1=[nbor.GetIdx(),a1i,a2i]
                        if(d1 not in rot_bond_3):
                           rot_bond_3.append(d1)
                           added=0 
                           for nbor2 in a2.GetAtoms(): 
                               d2=copy.copy(d1) 
                               if(nbor2.GetIdx() not in d1): 
                                   if(added==0):
                                     d2.append(nbor2.GetIdx())
                                     added=1
                                     dihedrals.append(d2)  

        rotor_dict[mol.GetTitle()]=dihedrals

    return nrot_dict,rotor_dict
    
    