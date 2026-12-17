"""The fieldplacer command."""
import sys


def main(argv=None):
    """
    Run the command line program.

    ``fieldplacer setup`` describes a new instrument, and ``fieldplacer name`` shows which star a name means.
    """
    argv = sys.argv[1:] if argv is None else list(argv)
    # Imported only when needed, as each takes a while to load
    if argv and argv[0] == 'setup':
        from . import setup_instrument
        return setup_instrument.main(argv[1:])
    if argv and argv[0] == 'name':
        from . import names
        return names.main(argv[1:])
    from . import predict_target_precision
    return predict_target_precision.main(argv)
