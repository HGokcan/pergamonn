import sys,os
from openeye import oechem
from openeye import oeomega
from rdkit import Chem
from pergamonn_utilities.get_unique_conformers import get_valid_mols

class generate_conformers():
    def __init__(self, config):
                 
        ## default parameters
        self.in_sdf=config['in_sdf']
        self.moltitle=config['moltitle']
        self.Nmax=config['nconf_max']
        self.engine=config['conformer_engine']
        self.device=config['device']
        self.use_gpu=config['use_gpu']
        self.confdir=config['confdir']
        
        if(self.moltitle is not None):
           self.out_sdf=config['confdir']+'/'+self.moltitle+"_conformers.sdf"
        else:   
           self.out_sdf=config['confdir']+'/'+self.in_sdf.split('/')[-1].split('.')[0]+"_conformers.sdf"
                    
    def generate_w_omega(self):
       
       omegaOpts = oeomega.OEOmegaOptions()
       omegaOpts.SetParameterVisibility(oechem.OEParamVisibility_Hidden)
       omegaOpts.SetParameterVisibility("-rms", oechem.OEParamVisibility_Simple)
       omegaOpts.SetParameterVisibility("-ewindow", oechem.OEParamVisibility_Simple)
       omegaOpts.SetParameterVisibility("-maxconfs", oechem.OEParamVisibility_Simple)

       #--------------
       omegaOpts.SetParameterVisibility("-sampleHydrogens", oechem.OEParamVisibility_Simple)
       omegaOpts.GetMolBuilderOptions().SetSampleHydrogens(True) #sample hydrogen atoms
       #-------------
        
       #some of these are from auto3d
       omegaOpts.GetTorDriveOptions().SetUseGPU(self.use_gpu)
       omegaOpts.SetStrictStereo(False)
       omegaOpts.SetWarts(True)
       omegaOpts.SetMaxConfs(self.Nmax)
       omegaOpts.SetEnergyWindow(999)
       omegaOpts.SetFixRMS(0.3)  
       omegaOpts.SetRangeIncrement(3)  #rotatable: 0-2, 3-5, 6-8, 9...
       omegaOpts.SetRMSRange("0.2, 0.4, 0.6, 0.8") 
       #--------------
       opts = oechem.OESimpleAppOptions(omegaOpts, "Omega", oechem.OEFileStringType_Mol, oechem.OEFileStringType_Mol3D)
    
       omegaOpts.UpdateValues(opts)
       omega = oeomega.OEOmega(omegaOpts)
       
       ifs = oechem.oemolistream()
       ifs.open(self.in_sdf)
    
       ofs = oechem.oemolostream()
       ofs.open(self.out_sdf)

       for mol in ifs.GetOEMols():
           if(self.moltitle is not None): mol.SetTitle(f'{self.moltitle}') #didnt work
        
           ret_code = omega.Build(mol)
           if ret_code == oeomega.OEOmegaReturnCode_Success:
               oechem.OEWriteMolecule(ofs, mol)
               could_generated=True
               molid=mol.GetTitle()
           else:
               molid=self.in_sdf.split('/')[-1].split('.')[0]
               print("  Omega couldnt generate conformers for %s : %s" % (molid, oeomega.OEGetOmegaError(ret_code)),file=sys.stdout , flush=True)
               could_generated=False
    
       return  could_generated,molid         
        
    def run(self):

      if(self.engine=='omega'):
         omega_out,molid=self.generate_w_omega()        

      valid_mols=None
      if(omega_out): 
         #purge invalid conformers
         #conformers
         suppl=Chem.SDMolSupplier(self.out_sdf,removeHs=False)
         conformers = [x for x in suppl]
     
         print('  Checking if generated molecules are valid for %s'%(molid),file=sys.stdout , flush=True) 
         mol_filter=get_valid_mols(conformers,do_rms=False)
         valid_mols=mol_filter.run()

      if(not os.path.exists(self.confdir)): os.mkdir(self.confdir)
      
      os.remove(self.out_sdf)

      if(valid_mols is not None):
         with Chem.SDWriter(self.out_sdf) as f:
            for mol in valid_mols:
                f.write(mol)

      return self.out_sdf,omega_out
      
      
