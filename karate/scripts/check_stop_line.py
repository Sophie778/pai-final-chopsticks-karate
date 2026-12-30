"""Decide the 50M-step gate from phase-zero evaluation rows in curve.jsonl."""
import argparse
import json
import math

GATE_STEPS = 50_000_000

def decision(row):
    if row['steps'] < GATE_STEPS:
        return None
    length = row.get('eval/avg_episode_length')
    reference = row.get('reference_steps')
    if (row.get('eval_from_phase_zero') is not True or reference is None
            or length is None or not math.isfinite(length) or reference <= 0):
        return 'STOP_LINE steps=%d decision=UNAVAILABLE reason=missing_phase_zero_length' % row['steps']
    ratio = length / reference
    return ('STOP_LINE steps=%d decision=%s survival_ratio=%.6f threshold=0.5'
            % (row['steps'], 'STOP' if ratio < .5 else 'CONTINUE', ratio))

def main():
    p = argparse.ArgumentParser(); p.add_argument('curve'); a = p.parse_args()
    with open(a.curve) as f:
        for line in f:
            result = decision(json.loads(line))
            if result is not None:
                print(result)
                return
    print('STOP_LINE decision=PENDING threshold_steps=50000000')

if __name__ == '__main__':
    main()
