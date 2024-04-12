echo "=========================================================================="
echo ""
echo "PES SCAN FOR BONDS"

echo ""
echo "1D - SCAN FOR SINGLE BOND"
echo ""
echo "  GAS : pes_bond_1D_gas.yaml"
python ../../pergamonn.py --calc pes --config pes_bond_1D_gas.yaml
python plot_pes.py pes_bond_1D_gas/pes_bond_1D_gas.json bond gas aimnet
echo ""
echo "2D - SCAN FOR TWO BONDS"
echo ""
echo "  GAS : pes_bond_2D_gas.yaml"
python ../../pergamonn.py --calc pes --config pes_bond_2D_gas.yaml
python plot_pes.py pes_bond_2D_gas/pes_bond_2D_gas.json bond gas aimnet
echo ""
echo "++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++"
echo ""
echo "PES SCAN FOR ANGLES"

echo ""
echo "1D - SCAN FOR SINGLE ANGLE"
echo ""
echo "  GAS : pes_angle_1D_gas.yaml"
python ../../pergamonn.py --calc pes --config pes_angle_1D_gas.yaml
python plot_pes.py pes_angle_1D_gas/pes_angle_1D_gas.json angle gas aimnet
echo ""
echo "2D - SCAN FOR TWO ANGLES"
echo ""
echo "  GAS : pes_angle_2D_gas.yaml"
python ../../pergamonn.py --calc pes --config pes_angle_2D_gas.yaml
python plot_pes.py pes_angle_2D_gas/pes_angle_2D_gas.json angle gas aimnet
echo ""
echo "++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++"
echo ""

echo "PES SCAN FOR TORSIONS"

echo "1D - SCAN FOR SINGLE DIHEDRAL"
echo ""
echo "  GAS : pes_torsion_1D_gas.yaml"
python ../../pergamonn.py --calc pes --config pes_torsion_1D_gas.yaml
python plot_pes.py pes_torsion_1D_gas/pes_torsion_1D_gas.json dihedral gas aimnet
echo ""
echo "  SOL : pes_torsion_1D_sol.yaml"
python ../../pergamonn.py --calc pes --config pes_torsion_1D_sol.yaml
python plot_pes.py pes_torsion_1D_sol/pes_torsion_1D_sol.json dihedral sol aimnet
echo ""
echo "--------------------------------------------------------------------------"
echo ""
echo "2D - SCAN FOR TWO DIHEDRALS"
echo ""
echo "  GAS : pes_torsion_2D_gas.yaml"
python ../../pergamonn.py --calc pes --config pes_torsion_2D_gas.yaml
python plot_pes.py pes_torsion_2D_gas/pes_torsion_2D_gas.json dihedral gas aimnet
echo ""
echo "  SOL : pes_torsion_2D_sol.yaml"
python ../../pergamonn.py --calc pes --config pes_torsion_2D_sol.yaml
python plot_pes.py pes_torsion_2D_sol/pes_torsion_2D_sol.json dihedral sol aimnet
echo ""
echo "--------------------------------------------------------------------------"
echo ""
echo "  GAS ANI2x: pes_torsion_2D_gas_ani.yaml"
python ../../pergamonn.py --calc pes --config pes_torsion_2D_gas_ani.yaml
python plot_pes.py pes_torsion_2D_gas_ani/pes_torsion_2D_gas_ani.json dihedral gas ani
echo ""

echo "=========================================================================="
echo ""
echo ""

