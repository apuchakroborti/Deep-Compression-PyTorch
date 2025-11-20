import argparse
import os

import torch

from net.models import LeNet
from net.quantization import apply_weight_sharing
import util

from scipy.sparse import csr_matrix, csc_matrix
# Encode / Decode models
def print_model_weight(model):
    original_total = 0
    
    print(f"{'Layer':<15} | {'size(in bytes)':>10}")
    print('-'*70)
    for name, param in model.named_parameters():
        if 'mask' in name:
            continue
        if 'weight' in name:
            weight = param.data.cpu().numpy()
            shape = weight.shape
            form = 'csr' if shape[0] < shape[1] else 'csc'
            mat = csr_matrix(weight) if shape[0] < shape[1] else csc_matrix(weight)

          
            # Print statistics
            original = mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes
    
            print(f"{name:<15} | {original:10}")
        original_total += original
        
    print('-'*70)
    print(f"{'total':15} | {original_total:>10}")


parser = argparse.ArgumentParser(description='This program quantizes weight by using weight sharing')
parser.add_argument('model', type=str, help='path to saved pruned model')
parser.add_argument('--no-cuda', action='store_true', default=False, help='disables CUDA training')
parser.add_argument('--output', default='saves/model_after_weight_sharing.ptmodel', type=str, help='path to model output')
args = parser.parse_args()

use_cuda = not args.no_cuda and torch.cuda.is_available()


# Define the model
model = torch.load(args.model)
print('accuracy before weight sharing')
util.test(model, use_cuda)

# Weight sharing
apply_weight_sharing(model)
print('accuacy after weight sharing')
util.test(model, use_cuda)

# Save the new model
os.makedirs('saves', exist_ok=True)
torch.save(model, args.output)
