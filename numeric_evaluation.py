"""Supplemental intact-context numeric NLL; never modifies training artifacts.
Run from the installed Context Integrity project; see --help. BASE is evaluated
once (not a training seed). Teacher forcing supplies preceding gold tokens;
this is a conditional prediction metric, not autonomous problem solving.
"""
import argparse
import csv
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from context_integrity.modeling import load_base_model, load_run, model_forward
from context_integrity.prepare import tokenize_example
from context_integrity.tokenization import load_tokenizer


def score_example(model, tokenizer, example):
    record = tokenize_example(example, tokenizer)
    device = next(model.parameters()).device
    ids = torch.tensor([[tokenizer.bos_token_id, *record['ids']]], device=device)
    if ids.shape[1] > model._ci_context_length:
        raise ValueError(f"Example exceeds context: {example['id']}")
    # Token i in text is at sequence index i+1 (BOS prepended), predicted by logit i.
    positions = sorted(record['target_by_token'])
    if not positions:
        raise ValueError(f"No numerical targets: {example['id']}")
    p = torch.tensor(positions, dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model_forward(model, ids, torch.zeros_like(ids),
                               torch.arange(ids.shape[1], device=device).unsqueeze(0))
        losses = F.cross_entropy(logits[0, p].float(), ids[0, p+1], reduction='none')
    return float(losses.sum()), len(positions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--splits', nargs='+', default=['dev'],
                        choices=['dev','test_id','test_ood_template','test_ood_length'])
    parser.add_argument('--conditions', nargs='+', default=['A','B','C','D','E'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[17,29,43])
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    root = args.root
    prepared = root / 'prepared'
    config = json.loads((prepared / 'manifest.json').read_text())['config']
    runs = [(c, s, root/'runs'/f'{c}_seed{s}') for c in args.conditions for s in args.seeds]
    manifests = [json.loads((p/'run_manifest.json').read_text()) for c,s,p in runs]
    if any(m['status'] != 'completed' for m in manifests):
        raise ValueError('All requested training runs must be complete.')
    precisions = {m['config']['training']['precision'] for m in manifests}
    if len(precisions) != 1:
        raise ValueError('Requested runs used different numerical precisions.')
    config['training']['precision'] = precisions.pop()
    config['training']['device'] = args.device
    tokenizer = load_tokenizer(config, prepared_dir=prepared)
    examples = {split: [json.loads(line) for line in (prepared/'raw'/f'{split}.jsonl').read_text().splitlines() if line.strip()] for split in args.splits}
    out = root / 'numeric_evaluation'
    out.mkdir(exist_ok=True)
    for condition, seed, path in [('BASE', None, None), *runs]:
        if path is None:
            model = load_base_model(config, tokenizer, device=args.device)
            tok = tokenizer
        else:
            model, tok, _ = load_run(path, device=args.device)
            if tok.get_vocab() != tokenizer.get_vocab():
                raise ValueError('Tokenizer differs from prepared tokenizer.')
        model.eval()
        tag = 'BASE' if seed is None else f'{condition}_seed{seed}'
        for split, items in examples.items():
            dest = out/f'{tag}_{split}.csv'
            tmp = dest.with_suffix('.tmp')
            total_loss = 0.0
            total_count = 0
            with tmp.open('w', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['condition','seed','split','example_id','family','template_id','numeric_loss_sum','numeric_tokens','numeric_nll'])
                for i, example in enumerate(items, 1):
                    loss, count = score_example(model, tok, example)
                    writer.writerow([condition, seed, split, example['id'], example['family'], example['template_id'], loss, count, loss/count])
                    total_loss += loss
                    total_count += count
                    if i % 50 == 0:
                        print(f'{tag} {split}: {i}/{len(items)}', flush=True)
            tmp.replace(dest)
            print(f'{tag} {split}: numeric NLL={total_loss/total_count:.5f} ({total_count} target tokens)', flush=True)
        del model
        if args.device.startswith('cuda'):
            torch.cuda.empty_cache()
    # Summarize only explicitly requested cells, not old unrelated outputs.
    summary = out / ('summary_' + '_'.join(args.splits) + '.csv')
    with summary.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['condition','seed','split','numeric_loss_sum','numeric_tokens','numeric_nll'])
        for condition, seed, _ in [('BASE',None,None), *runs]:
            tag = 'BASE' if seed is None else f'{condition}_seed{seed}'
            for split in args.splits:
                with (out/f'{tag}_{split}.csv').open() as f:
                    rows = list(csv.DictReader(f))
                loss = sum(float(r['numeric_loss_sum']) for r in rows)
                count = sum(int(r['numeric_tokens']) for r in rows)
                writer.writerow([condition,seed,split,loss,count,loss/count])
    print('Summary:', summary, flush=True)


if __name__ == '__main__':
    main()
