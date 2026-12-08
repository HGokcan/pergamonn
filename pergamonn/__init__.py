"""PergamoNN: molecular structure calculations with neural network potentials.

The calculation types live in the subpackages (mlip, opt_tools, lcse, binding, mm,
protein_tools, utilities); the command line is pergamonn.cli, reached as the installed
`pergamonn` command or with `python -m pergamonn`. Nothing is imported here, so importing
pergamonn costs nothing and never pulls in torch.
"""

__version__ = '0.2.0'
