import argparse
from types import SimpleNamespace
import yaml

def load_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file.')
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    opt = SimpleNamespace(**cfg)
    opt.num_degs = len(opt.degradation_classes)

    return opt

options = load_options()