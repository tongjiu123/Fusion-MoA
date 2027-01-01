"""Compare two saved request bodies without rerunning an Agent or changing data."""
import argparse
import json
from pathlib import Path
from qualification.request_compare import compare_requests


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--captured',type=Path,required=True)
    parser.add_argument('--recovered',type=Path,required=True)
    parser.add_argument('--protocol',choices=['anthropic','openai_chat'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=compare_requests(json.loads(args.captured.read_text()),json.loads(args.recovered.read_text()),
                            protocol=args.protocol,captured_ref=str(args.captured),recovered_ref=str(args.recovered))
    with args.output.open('x') as handle:
        json.dump(report,handle,ensure_ascii=False,indent=2)


if __name__=='__main__':
    main()
