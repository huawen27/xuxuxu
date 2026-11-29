"""Data audit and lightweight checks, with no model imports or downloads."""
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from semeval_task3.pipeline import prepare

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--output',default=str(ROOT)); args=parser.parse_args()
    cfg=json.loads((ROOT/'configs/sv.yaml').read_text(encoding='utf8'))
    cfg.update(data_dir=str(ROOT/'dev/SV'),subset_dir=str(ROOT/'input_data_development'),persistent_dir=args.output)
    ds,folds,report=prepare(cfg)
    print(json.dumps({k:report[k] for k in ('usages','words','periods','multi_label','subset_overlap','sampling_count_file')},ensure_ascii=False))
