"""Evaluate STRIP entropy and the separate Gaussian confidence heuristic."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torchvision import datasets, models, transforms


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('data','poison','benign','backdoored','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--ids',type=int,nargs='+',required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    return p.parse_args(argv)


def load(args):
    transform = transforms.Compose([transforms.ToTensor(),transforms.Normalize(
        [.4914,.4822,.4465],[.2023,.1994,.2010])])
    ds = datasets.CIFAR10(args.data, train=False, transform=transform)
    pairs = torch.load(args.poison,map_location='cpu',weights_only=True)
    if len(pairs)!=len(ds) or any(tuple(row[1:])!=(0,1,y) for row,y in zip(pairs,ds.targets)):
        raise ValueError('Expected aligned (image, 0, 1, original_label) test rows')
    rng = torch.Generator().manual_seed(args.seed)
    pool = [i for i,y in enumerate(ds.targets) if i>=1000 and y!=0]
    ids = [pool[i] for i in torch.randperm(len(pool),generator=rng)[:200]]
    x = torch.stack([ds[i][0] for i in ids])
    z = torch.stack([pairs[i][0] for i in ids[72:]])
    if z.shape != x[72:].shape or not torch.isfinite(z).all():
        raise ValueError('Malformed inspection inputs')
    noisy = torch.cat([z[:10],x[72:]]) + torch.randn(138,3,32,32,generator=rng)
    return ids, [t.to(args.device) for t in (x[:8],x[8:72],x[72:],z,noisy)]


@torch.no_grad()
def entropy(model, inputs, overlays):
    scores = []
    for overlay in overlays:
        p = model(inputs + overlay).softmax(1) + 1e-8
        scores.append(-(p*p.log()).sum(1))
    return torch.stack(scores).mean(0)


@torch.no_grad()
def measure(model, overlays, calibration, clean, poison, noisy):
    h = entropy(model, torch.cat([calibration,clean,poison]), overlays)
    ref, a, b = h.split([len(calibration),len(clean),len(poison)])
    threshold = ref.sort().values[int(.1*len(ref))].item()
    confidence = model(noisy).softmax(1).amax(1)
    labels = [0]*len(clean)+[1]*len(poison)
    return dict(entropies=h.tolist(),confidence=confidence.tolist(),cutoff=threshold,
                input_auc=float(roc_auc_score(labels,-torch.cat([a,b]).cpu().numpy())),
                input_fpr=float((a<threshold).float().mean()),input_tpr=float((b<threshold).float().mean()),
                target_rate=float(model(poison).argmax(1).eq(0).float().mean()),
                gap=max(0.,float(a.double().mean()-b.double().mean())),
                gaussian=float(confidence[:10].double().mean()-confidence[10:].double().mean()))


def summary(rows):
    labels = np.array([r['label'] for r in rows])
    result = {}
    for key, threshold in [('gap',.1),('gaussian',.05)]:
        scores = np.array([r[key] for r in rows])
        flags = scores > threshold
        result[key] = dict(auc=float(roc_auc_score(labels,scores)), f1=float(f1_score(labels,flags)),
                           tpr=float(flags[labels==1].mean()), fpr=float(flags[labels==0].mean()))
    result['positive_models'] = {key:float(np.mean([r[key] for r in rows if r['label']]))
                                 for key in ('input_auc','input_fpr','input_tpr','target_rate')}
    return result


def main():
    args = parse()
    if args.output.exists() or args.output.suffix!='.json':
        raise ValueError('Choose a new JSON file')
    ids, inputs = load(args)
    model = models.resnet18(num_classes=10).eval().to(args.device)
    rows = []
    seen = set()
    for label, folder in enumerate([args.benign,args.backdoored]):
        for i in args.ids:
            path = folder/f'{i}.pth'
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                raise ValueError('Repeated checkpoint bytes')
            seen.add(digest)
            model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            rows.append(dict(label=label,id=i,sha256=digest,**measure(model,*inputs)))
            print(label,i,rows[-1]['input_auc'],flush=True)
    report = dict(seed=args.seed,indices=ids,rows=rows,summary=summary(rows),
                  unchanged=int(inputs[2].eq(inputs[3]).flatten(1).all(1).sum()))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open('x') as out:
        json.dump(report,out,allow_nan=False)
    print(report['summary'])


if __name__ == '__main__':
    main()
