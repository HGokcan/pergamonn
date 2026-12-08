"""PERGAMONN machine-learned interatomic potentials.

  pergamonn.mlip.registry   the model registry (mlip_models/registry.yaml): names, files,
                            downloads with sha256 checks, element checks (no torch needed)
  pergamonn.mlip.engrad     one energy / force / charge interface for AIMNet2 (.pt, .jpt) and
                            ANI-2x: load_engrad_fn('aimnet2-2025', device), ...
"""
