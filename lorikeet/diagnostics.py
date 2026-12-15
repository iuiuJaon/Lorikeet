import argparse
import json
import sys


class PublicArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, 'Invalid command-line arguments. Use --help for usage.\n')


def run_cli(operation, *args, **kwargs):
    """Report failures without echoing local paths, arguments, or tracebacks."""
    try:
        operation(*args, **kwargs)
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        if isinstance(error, FileNotFoundError):
            kind, message = 'missing_file', 'A required file is missing. Check the supplied input and model files.'
        elif isinstance(error, FileExistsError):
            kind, message = 'existing_output', 'The output already exists. Choose an empty destination.'
        elif isinstance(error, PermissionError):
            kind, message = 'permission_denied', 'Check read and write permissions for the supplied files.'
        elif isinstance(error, ImportError):
            kind, message = 'missing_dependency', 'Install the dependencies listed in requirements.txt.'
        elif isinstance(error, (ValueError, TypeError, KeyError)):
            kind, message = 'invalid_input', 'Check the request fields, configuration, and checkpoint compatibility.'
        else:
            kind, message = 'runtime_error', 'Check model compatibility, available memory, and runtime dependencies.'
        print(json.dumps({'status': 'failed', 'error': kind, 'message': message}), file=sys.stderr, flush=True)
        return 1
    return 0
