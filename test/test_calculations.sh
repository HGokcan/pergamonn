maindir="/Users/gokcan/Documents/PROJECTS/ligand_binding_energy/binding_energy_codes/compute_binding_energy/compute_bindind_src/pergamonn/test"

echo "TEST ALL"
echo ""
echo "EXTRACT SUBSTRUCTURE (CAPPED PROTEIN)"
cd extract_sub_protein
python ../../pergamonn.py --calc extract --config extract_substructure_merck_sphere.yaml 
python ../../pergamonn.py --calc extract --config extract_substructure_merck_not_sphere.yaml
 
echo ""
echo "DONE"
echo "========================================================================="
echo ""

cd $maindir


echo "INSTANTANEOUS PROPS"
cd instantaneous_props/
bash test_instant.sh
echo ""
echo "DONE"
echo "========================================================================="
echo ""

cd $maindir


echo "PES"
cd pes_test/
bash pes_bond_angle_torsion.sh
echo ""
echo "DONE"
echo "========================================================================="
echo ""
cd $maindir


echo "OPTIMIZATION"
cd optimization
bash test_opt.sh
echo ""
echo "DONE"
echo "========================================================================="
echo ""

cd $maindir


echo "BINDING AND INTERACTION ENERGY"
cd binding_and_interaction_tests/
bash test_binding.sh
echo ""
echo "DONE"
echo "========================================================================="
echo ""

cd $maindir

echo "LIGAND STRAIN"
cd ligand_strain_test
python ../../pergamonn.py --calc strain --config lig_test_settings.yaml
echo ""
echo "DONE"
echo "========================================================================="
echo ""

cd $maindir




