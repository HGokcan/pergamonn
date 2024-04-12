
cd local_opt
bash test_local_opt.sh test_local_opt.out
cd ../

cd restrain_opt_all_torsions      
bash test_tor_rest_opt.sh test_tor_rest_opt.out
cd ../

cd restrain_opt_selected_torsions
bash test_tor_rest_opt.sh test_tor_rest_opt.out
cd ../

cd restrain_opt_selected_angles
bash test_ang_rest_opt.sh test_ang_rest_opt.out
cd ../


cd restrain_opt_selected_bonds
bash test_bond_rest_opt.sh test_bond_rest_opt.out
cd ../