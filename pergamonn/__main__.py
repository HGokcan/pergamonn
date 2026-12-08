"""`python -m pergamonn`: the same entry point as the installed `pergamonn` command.

cli.py cannot be run as a file any more: it is inside the package, so its own
`from pergamonn.utilities import ...` needs the folder that HOLDS pergamonn/ on sys.path,
which is what -m gives (with the package installed, or PYTHONPATH set to that folder).
"""
from pergamonn.cli import main

raise SystemExit(main())
