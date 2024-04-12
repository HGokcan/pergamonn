echo "GAS, NO QBC, NO SOLVATION"
python ../../pergamonn.py --calc instant --config gas_do_qbc_F_solvation_F_with_file.yaml 

echo "SOL, NO QBC, NO SOLVATION"    
python ../../pergamonn.py --calc instant --config sol_do_qbc_F_solvation_F_with_file.yaml

echo "GAS AND SOLVENT, NO QBC, NO SOLVATION"     
python ../../pergamonn.py --calc instant --config gas_sol_do_qbc_F_solvation_F_with_file.yaml

echo "GAS, DO QBC, NO SOLVATION"
python ../../pergamonn.py --calc instant --config gas_do_qbc_T_solvation_F_with_file.yaml  

echo "GAS, DO QBC, COMPUTE SOLVATION"    
python ../../pergamonn.py --calc instant --config gas_do_qbc_T_solvation_T_with_file.yaml 

echo "GAS, DO QBC, COMPUTE SOLVATION FOR FILES UNDER DIRECTORY" 
python ../../pergamonn.py --calc instant --config gas_do_qbc_T_solvation_T_with_dir.yaml


