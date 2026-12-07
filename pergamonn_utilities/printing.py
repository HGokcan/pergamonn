"""Console/log printing helpers shared by all PERGAMONN calculations."""
import sys

SEPARATOR = '-' * 81


def pergamonn_header():
    print("""
=================================================================================
    ____    _____   ____     ____      _      __  __    ___    _   _   _   _
   |  _ \\  | ____| |  _ \\   / ___|    / \\    |  \\/  |  / _ \\  | \\ | | | \\ | |
   | |_) | |  _|   | |_) | | |  _    / _ \\   | |\\/| | | | | | |  \\| | |  \\| |
   |  __/  | |___  |  _ <  | |_| |  / ___ \\  | |  | | | |_| | | |\\  | | |\\  |
   |_|     |_____| |_| \\_\\  \\____| /_/   \\_\\ |_|  |_|  \\___/  |_| \\_| |_| \\_|

=================================================================================
                          AUTHOR: HATICE GOKCAN
    """)
    print("\n")
    print(SEPARATOR)


def stop(message, code=1):
    """Report '@ ERROR: ...' and exit.

    The message goes to the log and, when stdout is redirected into one, to the terminal as
    well: a run that stops because of its input has to say so where the person is looking.
    """
    text = f'@ ERROR: {message}'
    print(text, flush=True)
    if sys.stdout is not sys.__stdout__:
        print(text, file=sys.__stdout__, flush=True)
    sys.exit(code)


def print_section_header(banner, config_dict):
    """Print a calculation banner followed by a key/value table of its settings."""
    out = sys.stdout
    print(banner, file=out, flush=True)
    print(SEPARATOR, file=out, flush=True)
    print("\n\n", file=out, flush=True)
    for key, val in config_dict.items():
        print('%-30s : %-50s' % (str(key), str(val)), file=out, flush=True)
    print('\n', file=out, flush=True)
    print(SEPARATOR, file=out, flush=True)
    print("\n\n", file=out, flush=True)
