"""Explicit offline fit/predict commands. Never starts models or a Gateway."""
import argparse
import json
from pathlib import Path

from .features import FEATURE_NAMES, from_decision_state
from .model import fit, load, predict, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    features = commands.add_parser('features', help='View numeric features from an existing decision-state JSON')
    features.add_argument('--state', type=Path, required=True)
    features.add_argument('--messages', type=Path)
    features.add_argument('--remaining-agent-seconds', type=float)
    training = commands.add_parser('fit', help='Fit an explicitly supplied point-randomized training split')
    training.add_argument('--rows', type=Path, required=True)
    training.add_argument('--output', type=Path, required=True)
    training.add_argument('--steps', type=int, required=True)
    training.add_argument('--learning-rate', type=float, required=True)
    training.add_argument('--l2', type=float, required=True)
    prediction = commands.add_parser('predict', help='Return both outcome/cost estimates, never dispatch an action')
    prediction.add_argument('--model', type=Path, required=True)
    prediction.add_argument('--features', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'features':
        state = json.loads(args.state.read_text())
        if state.get('event_type') == 'decision_state':
            state = state['data']['features']
        messages = json.loads(args.messages.read_text()) if args.messages else None
        if isinstance(messages, dict):
            messages = messages['messages']
        result = from_decision_state(state, messages=messages,
                                     remaining_agent_seconds=args.remaining_agent_seconds)
    elif args.command == 'fit':
        rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
        model = fit(rows, FEATURE_NAMES, steps=args.steps, learning_rate=args.learning_rate, l2=args.l2)
        save(model, args.output)
        result = {'status':model['status'], 'support':model['support'], 'production_change':False}
    else:
        result = predict(load(args.model), json.loads(args.features.read_text()))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
