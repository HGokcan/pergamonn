import os
import sys
import textwrap
import argparse

import warnings
warnings.filterwarnings("ignore")


def pergamonn_header():

    print("""      
=================================================================================
    ____    _____   ____     ____      _      __  __    ___    _   _   _   _ 
   |  _ \  | ____| |  _ \   / ___|    / \    |  \/  |  / _ \  | \ | | | \ | |
   | |_) | |  _|   | |_) | | |  _    / _ \   | |\/| | | | | | |  \| | |  \| |
   |  __/  | |___  |  _ <  | |_| |  / ___ \  | |  | | | |_| | | |\  | | |\  |
   |_|     |_____| |_| \_\  \____| /_/   \_\ |_|  |_|  \___/  |_| \_| |_| \_|
  
=================================================================================
                          AUTHOR: HATICE GOKCAN
    """)       
    print("\n")
    print('---------------------------------------------------------------------------------')  
    
if __name__ == "__main__":

    ht1=textwrap.dedent('''\
         calculation type. Can be; 
           * binding for protein ligand interaction/binding energy calculations 
               NEEDS TESTS FOR calc_type: inter_opt
               part of pergamonn_binding
           * strain  for ligand conformational strain energy calculations  
             default is binding 
               NEEDS TESTS 
               part of pergamonn_strain
           * extract for extracting substructure 
               (WORKS BUT I NEED TO FIND SMARTER WAY TO CAPPED PDB WRITING) 
               part of pergamonn_protein_tools  
           * instant for instantaneous energies. Allows doing;
                + QBC (FOR GAS MODELS)
                + GAS
                + CPCM
                + SOLVATION ENERGY (GAS-CPCM)
                Outputs a json file and sdf file for inputs which has 
                information about energies and predicted charges (per model)   
                
           * combine for combining protein PDB with ligands. 
             It uses amber-openmm combo to do it.
               NEEDS TESTING    
               will be part of pergamonn_protein_tools or amber_openmm_tools
           * MMmin to perform minimization with amber. 
               NEEDS TESTING
               part of amber_openmm_tools. I may remove this later but keeping it for now
           * sim to perform simulation 
               HAVE CODE FOR ASE BUT ISNT IMPLEMNTATED YET
               will be part of pergamonn_sim ???
               need to implement all options for thermostate barostat etc         
           * pes scan bonds/angles/dihedrals. 
               HAVE CODE BUT ISNT IMPLEMNTATED YET
               will be part of pergamonn_opt_tools
           * parametrize for parametrizing dihedrals for MD
               HAVE CODE BUT ISNT IMPLEMNTATED YET, AND IT NEEDS TESTS
               not exists but will be part of pergamonn_parametrize
           * charge for partial charges of atoms
               HAVE CODE BUT ISNT IMPLEMNTATED YET
               will be part of pergamonn_utilities (or opt_tools ?)
           * opt for optimization (full/torsional restrains)
               HAVE REQUIRED MODULES ALREADY, NEED TO IMPLEMENT THE OPTION   
               will be part of pergamonn_opt_tools
           * global for global minima search 
               (almost same with auto3d but since I have machinery I will add option,
                and maybe in log file I can say 
                using machinery that is tested for ligand strain 
                but for a more detailed search check auto3d)
               HAVE REQUIRED MODULES ALREADY, NEED TO IMPLEMENT THE OPTION  
               will be part of pergamonn_opt_tools  
           * nngbsa (?) for averaging interaction energy and/or binding free energy
               NEED TO CHECK      
               will be part of pergamonn_binding
           * mlmm THIS IS STILL UNDER DEVELOPMENT
               will be part of ??? maybe pergamonn_mlmm
           * reaction
               WHEN REACTION POTENTIAL IS DEVELOPED
               MAYBE WILL DO SOMETHING LIKE UMBRELLA SAMPLING ???
           * solvation for solvation energy
               CURRENTLY I DO THIS BY AIMNET CPCM AND GAS MODELS 
               WHEN inter IS CALCULATION TYPE
               SO IT IS IMPLICIT SOLVENT. BUT FOR EXPLICIT
               NEED IMPLEMNTING (KINDA LIKE TINKER PAPER)       
               IT CAN GET BETTER WHEN WE HAVE ML/MM TOO       
         ''')
 
    ht2=textwrap.dedent('''\
         yaml file for calculation settings and must be provided       
         ''') 

    ht3=textwrap.dedent('''\
         log file for calculations. If it is provided it overwrites logfile 
         given in yaml.   
         (NEEDS TESTING. FOR NOW DONT USE IT JUST IN CASE. INSTEAD GIVE IT IN YAML)    
         ''') 
                          
    parser = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--calc', type=str, default='binding', help=ht1)
    parser.add_argument('--config', type=str, default=None,help=ht2)
    parser.add_argument('--logfile', type=str, default=None,help=ht2)

    
    args = parser.parse_args()

    if(args.config is None):
       print('a yaml file for calculation settings should be provided with --config yamlfile.yaml')
       sys.exit(-1)    
    
    if(args.calc=='binding'):
        from pergamonn_binding.pergamonn_binding import pergamonn_binding_ener
        calc_bind=pergamonn_binding_ener(config=args.config,logfile=args.logfile)
        calc_bind.run()

    elif(args.calc=='strain'):
        '''
        ############################################################
        EXTRACT SUBSTRUCTURES
        ############################################################
        '''   
        from pergamonn_strain.pergamonn_ligand_strain import compute_ligand_strain
        strain_calculator=compute_ligand_strain(config=args.config)
        strain_calculator.run()
        
    elif(args.calc=='opt'):
        '''
        ############################################################
        EXTRACT SUBSTRUCTURES
        ############################################################
        '''   
        from pergamonn_opt_tools.calc_optimization import calc_optimization
        optimizer=calc_optimization(config=args.config)
        optimizer.run()


    elif(args.calc=='instant'):
        '''
        ############################################################
        EXTRACT SUBSTRUCTURES
        ############################################################
        '''   
        from pergamonn_opt_tools.calc_instantaneous import calc_instantaneous
        inst_calculator=calc_instantaneous(config=args.config)
        inst_calculator.run()
        
    elif(args.calc=='pes'):
        '''
        ############################################################
        EXTRACT SUBSTRUCTURES
        ############################################################
        '''   
        from pergamonn_opt_tools.calc_pes import calc_pes
        pes_finder=calc_pes(config=args.config)
        pes_finder.run()


                        
    elif(args.calc=='extract'):
        '''
        ############################################################
        EXTRACT SUBSTRUCTURES
        ############################################################
        '''   
        from pergamonn_protein_tools.extract_subprot import extract_subprot
        extractP=extract_subprot(config=args.config)
        extractP.run()
                
    elif(args.calc=='combine'):  
        '''
        ############################################################
        COMBINE PROTEIN AND LIGANDS
        ############################################################
        '''    
        from amber_openmm_tools.check_and_combine_PL import run_combiner
        run_combiner(config=args.config)

    elif(args.calc=='MMmin'):

        '''
        ############################################################
        PERFORM MINIMIZATION WITH MM FORCE FIELD
        ############################################################
        '''    
         
        from amber_openmm_tools.perform_min import run_mm_minimizer
        run_mm_minimizer(config=args.config)

        
    elif(args.calc=='parametrize'):

        '''
        ############################################################
        PERFORM MINIMIZATION WITH MM FORCE FIELD
        ############################################################
        '''    
         
        from pergamonn_parametrize.pergamonn_parametrize import parametrizer
        param_calculator=parametrizer(config=args.config)
        param_calculator.run()
        
        
                
      
      