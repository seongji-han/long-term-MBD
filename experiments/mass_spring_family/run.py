import argparse
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=('verify', 'replay', 'summary'), default='verify')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    script = 'analysis/summarize_family_246.py' if args.task == 'summary' else 'verify_saved_models.py'
    command = [sys.executable, str(root / script)]
    if args.task == 'replay':
        command.append('--replay')
    if args.output is not None:
        if args.task == 'summary':
            parser.error('--output is available for verify and replay')
        command += ['--output', str(args.output.resolve())]
    subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
