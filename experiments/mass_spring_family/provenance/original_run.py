import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def status():
    rows=[]
    for method in ('MLP','LSTM','PINN','NeuralODE','SINDy_PI'):
        for n in (2,4,8):
            case=ROOT/'results'/method/f'N{n}'
            rows.append({'method':method,'dof':n,'selection_saved':(case/'selection.json').exists(),
                         'predictions_saved':len(list(case.glob('seed_*/prediction.npz')))})
    print(json.dumps(rows,indent=2))


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--task',choices=('status','reference','MLP','LSTM','PINN','NeuralODE','SINDy_PI','evaluate'),default='status')
    args,extra=parser.parse_known_args(argv)
    if args.task=='status':
        if extra: parser.error('Unexpected arguments: '+' '.join(extra))
        return status()
    mapping={'reference':'system.py','MLP':'methods/mlp_lstm.py','LSTM':'methods/mlp_lstm.py',
             'PINN':'methods/pinn.py','NeuralODE':'methods/neural_ode.py','SINDy_PI':'methods/sindy.py','evaluate':'evaluate.py'}
    if args.task in ('MLP','LSTM'):
        extra=['--methods',args.task]+extra
    if args.task=='PINN' and '--mode' not in extra:
        extra=['--mode','train']+extra
    result=subprocess.run([sys.executable,str(ROOT/mapping[args.task]),*extra],cwd=ROOT)
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__=='__main__':
    main()
