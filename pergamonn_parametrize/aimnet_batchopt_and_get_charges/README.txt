This code is for personal use only
I obtained it from private repo created by Roman Zubatyuk
Please do not share before asking his permission


This code will run batched optimization on gpu (if exists, otherwise on cpu)
It can run an sdf file containing single molecule or multiple molecules
Outputs will be sdf, and pdb file(s) containing aimnet predicted partial charges
on bfactor column
   
HOW TO RUN: 

   python PATH_TO_FILE/get_aimnet_charges.py INPUT_SDF_FILE
   
   Please check test folders to understand outputs but in general
   
        If we have an sdf file containing 2 molecules that are named(titles)
           mol1, and mol2
        
        outputs will be:
           input_sdf_filename_opt.sdf -> containing aimnet_charges in molecule data dict
           mol1.pdb -> charges on bfactor column
           mol2.pdb -> charges on bfactor column
           
        If there is a single molecule the same nomenclature will be used, so
           outputs: 
               input_sdf_filename_opt.sdf 
               mol_title_in_input_sdf.pdb  
  

