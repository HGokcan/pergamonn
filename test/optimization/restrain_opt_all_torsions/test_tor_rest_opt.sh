echo "OPTIMIZATION WITH TORSIONAL RESTRAINS TO ROTATABLE BONDS FOUND USING RDKIT"

echo "FULL (LOCAL) OPTIMIZATION IN VACUO"
echo ""
echo "SINGLE MODEL AND NO QBC: "
echo "   gas_ensemble_F_do_qbc_F_restrain_T_single_model_T"
python ../../../pergamonn.py --calc opt --config gas_ensemble_F_do_qbc_F_restrain_T_single_model_T.yaml
echo ""

echo "ENSEMBLE OF MODELS AND NO QBC: "
echo "   gas_ensemble_T_do_qbc_F_restrain_T_single_model_F"
python ../../../pergamonn.py --calc opt --config gas_ensemble_T_do_qbc_F_restrain_T_single_model_F.yaml
echo ""

echo "ONLY QBC (EACH MODEL IN ENSMEBLE IS USED FOR SEPARATE CALCULATIONS)"
echo "   gas_ensemble_F_do_qbc_T_restrain_T_single_model_F"
python ../../../pergamonn.py --calc opt --config gas_ensemble_F_do_qbc_T_restrain_T_single_model_F.yaml
echo ""

echo "BOTH ENSEMBLE OF MODELS AND QBC :"
echo "   gas_ensemble_T_do_qbc_T_restrain_T_single_model_F"
python ../../../pergamonn.py --calc opt --config gas_ensemble_T_do_qbc_T_restrain_T_single_model_F.yaml
echo ""

echo "========================================================================="
echo ""
echo "FULL (LOCAL) OPTIMIZATION IN IMPLICIT SOLVENT"
echo ""
echo "ALWAYS ENSEMBLE OF MODELS AND NO QBC :"
echo "   sol_ensemble_T_do_qbc_F_restrain_T_single_model_F"
echo ""
python ../../../pergamonn.py --calc opt --config sol_ensemble_T_do_qbc_F_restrain_T_single_model_F.yaml

echo ""

echo "========================================================================="