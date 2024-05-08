import sys,os
import numpy as np
import Bio.PDB

'''
##############################################################
#class to prepare protein pdb files for amber
#making sure the residue nomenclature is correct

#how to call
from ambertools_ready_prot_pdb_fix import prep_prot_for_amber

fixer=prep_prot_for_amber(pdbin,haveH=True)
pdbout=fixer.fix_pdb()

##############################################################
''' 


class prep_prot_for_amber:

    def __init__(self,inpdb,outpdb=None,disulfs=None,haveH=True,
                      hetmol=None,keep_wat=False,keep_ion='ion'):
                      
        self.inpdb = inpdb
        self.outpdb = outpdb
        self.haveH = haveH
        self.keep_ion=keep_ion
        
        self.hetmol=hetmol
        self.keep_wat=keep_wat
           
        if(outpdb is None):
           self.outpdb=inpdb.split('.')[0]+"_fixed.pdb"

        self.correct_rnames=None
        self.correct_rno=None
        self.correct_chid=None        

        self.disulfs=disulfs
        
                
    def get_ssbond_rno(self,pdbin):

       #print("Running pdb4amber to obtain amber numbering")
       pdbo=pdbin.split('.')[0]+".pdb4amber.pdb"
       cmd="pdb4amber -i" + pdbin +" -l pdb4amber.log > "+pdbo
       os.system(cmd)

       ssbond_amber=dict()
       
       with open('stdout_renum.txt', 'r') as f:
         contents = f.readlines()
         
       finished=[]   
       for ds in self.disulfs:
           ds_a=[]
           for i,line in enumerate(contents):
               row=line.strip().split()
               #CYX A    30    CYX    31
               if( str(row[2])==str(ds[0]) and str(row[1])==str(ds[2]) ):
                   if(row[4] not in finished):
                      ds_a.append(row[4].strip())
                      finished.append(row[4])
               elif( str(row[2])==str(ds[1]) and str(row[1])==str(ds[3]) ):
                   if(row[4] not in finished):
                      ds_a.append(row[4].strip())
                      finished.append(row[4])             
           
           if(len(ds_a)==2):    
              ssbond_amber[ds_a[0]]=ds_a[1]


                                        
       if os.path.exists("stdout_nonprot.pdb"):os.remove("stdout_nonprot.pdb")
       if os.path.exists("stdout_sslink"): os.remove("stdout_sslink")
       if os.path.exists("stdout_renum.txt"): os.remove("stdout_renum.txt")
       if os.path.exists("pdb4amber.log"): os.remove("pdb4amber.log")

       return ssbond_amber,pdbo



    def correct_resnames(self):

        amino_acids=['']
        pdbcode=self.inpdb.split('.')[0]
        structure = Bio.PDB.PDBParser().get_structure(pdbcode, self.inpdb)
        residues=[x for x in structure.get_residues()]
        
        
        res_tuple_dict=dict()
        
        for j,res in enumerate(residues):
            atoms=[x.name for x in res.get_atoms()]
            rname=res.get_resname().strip()
            for atom in res:
                a_rno=int(atom.get_full_id()[3][1])
                ch_id=atom.get_full_id()[2]
                if(rname=='ASP'):
                   if( ('HD1' in atoms and 'HD2' not in atoms) or 
                       ('HD2' in atoms and 'HD1' not in atoms)):   
                          key=str(a_rno)+'_'+ch_id
                          res_tuple_dict[key]='ASH'                                        
                                                 
                elif(rname=='GLU'):
                   if( ('HE1' in atoms and 'HE2' not in atoms) or 
                       ('HE2' in atoms and 'HE1' not in atoms)):                   
                          key=str(a_rno)+'_'+ch_id
                          res_tuple_dict[key]='GLH'  
                                                                    
                elif(rname=='HIS'):
                    #print(res)
                    if('HD1' in atoms and 'HE2' in atoms): 
                          key=str(a_rno)+'_'+ch_id
                          res_tuple_dict[key]='HIP'           
                    if('HD1' in atoms and 'HE2' not in atoms): 
                          key=str(a_rno)+'_'+ch_id
                          res_tuple_dict[key]='HID'          
                    if('HD1' not in atoms and 'HE2' in atoms): 
                          key=str(a_rno)+'_'+ch_id
                          res_tuple_dict[key]='HIE'                               

                elif(rname=='CYS'):
                   
                   if(self.disulfs is not None):
                       for ds in self.disulfs:
                          if( (a_rno==int(ds[0]) and ch_id==ds[2]) or 
                              (a_rno==int(ds[1]) and ch_id==ds[3]) ):
                               key=str(a_rno)+'_'+ch_id
                               res_tuple_dict[key]='CYX'  

        return res_tuple_dict
                            
                                           
    def read_pdb(self):

        type_atm=[]
        atomno=[]
        atomname=[]
        altloc=[]
        residuenames=[]
        chain_id=[]
        residuenumbers=[]
        symbols=[]
        positions=np.empty((0,3),float)
        ligname=None
        f = open(self.inpdb, "r")    
        for lines in f.readlines():
            if lines.startswith('ATOM') or lines.startswith('HETATM'):   

                    
                line = lines.rstrip('\n')

                type_atm.append(line[0:6].strip()) #ATOM or HETATM
                atomno.append(line[6:11].strip())
                atomname.append(line[12:16].strip())
                altloc.append(line[16].strip())
                residuenames.append(line[17:20].strip())
                chain_id.append(line[21].strip())
                residuenumbers.append(line[22:26].strip())#.split() #[0]
                
                coord = np.array([float(line[30:38]),
                                float(line[38:46]),
                                float(line[46:54])], dtype=np.float64)
                                
                positions=np.vstack([positions, coord])
                symbols.append(line[76:78].strip().upper())  

                           
        f.close()  
        
        #outs=[residuenames,residuenumbers,atomname,symbols,positions,chain_id,type_atm,atomno,ligname]
        outs=[residuenames,residuenumbers,atomname,symbols,positions,chain_id,type_atm,atomno]
        
        return outs
    
    
    def fix_pdb(self):   

        
        pdbformat="{:6s}{:5d} {:^4s}{:1s}{:3s} {:1s}{:4d}{:1s}   {:8.3f}{:8.3f}{:8.3f}{:6.2f}{:6.2f}           {:<4s}\n"
        #         "{:6s}{:5d} {:^4s}{:1s}{:3s} {:1s}{:4d}{:1s}   {:8.3f}{:8.3f}{:8.3f}{:6.2f}{:6.2f}          {:>2s}{:2s}"
        if(self.haveH):
           res_tuple_dict=self.correct_resnames()
           
        _o=self.read_pdb()
        rnames=_o[0]
        rno=_o[1]
        aname=_o[2]
        asymb=_o[3]
        coords=_o[4]
        chain=_o[5]
        atype=_o[6]
        aidx=_o[7]
        #ligname=_o[8]

        for i in range(len(rnames)):
            key=str(rno[i])+'_'+str(chain[i])
            if key in res_tuple_dict.keys():
               rnames[i]=res_tuple_dict[key]

               
        fo = open(self.outpdb, 'w') 
        
        for i in range(len(rnames)): 

           if((rnames[i]!='ACE' and rnames[i]!='NME' and rnames[i]!='NMA') and
               asymb[i]!='H' and 
               (aname[i]=='H1' or aname[i]=='H2' or aname[i]!='HXT')):
             
             #if(atype[i]=='HETATM' and (rnames[i]!='HOH' or rnames[i]!=self.keep_ion)):
             #   continue

             if(atype[i]=='HETATM' and self.hetmol is None and 
               (rnames[i]!='HOH' or rnames[i]!=self.keep_ion)):
                continue
                              
             if(rnames[i]=='HOH' and not self.keep_wat):
                continue
             
             
             #print(i,rnames[i])                                              
             a=atype[i]        #HETATM/ATOM
             b=int(float(aidx[i]))         #atom no
             c=aname[i]        #atom name
             d=rnames[i]       #residue name
             e=chain[i]               #chain
             f=int(float(rno[i]))     #residue number   
             x=coords[i][0]    #x coordinate
             y=coords[i][1]    #y coordinate
             z=coords[i][2]    #z coordinate
             g=1.0             #
             k=asymb[i]        #element/atomtype
             j=' '             #alternate location or empty space
             h=1.0             #bfactor
      
             fo.write(pdbformat.format(a,b,c,j,d,e,f,j,x,y,z,g,h,k))
      
        fo.write('END\n')
               
        
        fo.close() 

        
        ss_bonds=None
        if(self.disulfs is not None):
           ss_bonds,pdbo=self.get_ssbond_rno(self.outpdb)
           if(os.path.exists(self.outpdb)): os.remove(self.outpdb)
           os.rename(pdbo,self.outpdb)
        
        return ss_bonds


