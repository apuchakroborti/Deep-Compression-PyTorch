import torch
import numpy as np
from sklearn.cluster import KMeans
from scipy.sparse import csc_matrix, csr_matrix


def apply_weight_sharing(model, bits=5):
    """
    Applies weight sharing to the given model
    """
    original_weight_inbytes = 0
    shared_weight_inbytes = 0
   
    for module in model.children():
        dev = module.weight.device
        weight = module.weight.data.cpu().numpy()
        orignal_size_in_bytes = weight.nbytes
        original_weight_inbytes+=orignal_size_in_bytes
        
        shape = weight.shape
        mat = csr_matrix(weight) if shape[0] < shape[1] else csc_matrix(weight)

        min_ = min(mat.data)
        max_ = max(mat.data)
        space = np.linspace(min_, max_, num=2**bits)
        # kmeans = KMeans(n_clusters=len(space), init=space.reshape(-1,1), n_init=1, precompute_distances=True, algorithm="full")
        # the code won't run, if we don't remove precompute_distances=True for the python version 3.7+
        kmeans = KMeans(n_clusters=len(space), init=space.reshape(-1,1), n_init=1, algorithm="full")
        kmeans.fit(mat.data.reshape(-1,1))
        new_weight = kmeans.cluster_centers_[kmeans.labels_].reshape(-1)
        shared_size_in_bytes = new_weight.nbytes
        print(f"{'original weight(bytes)':28} | {original_weight_inbytes:>10} | {'after shared weight(bytes)':15} | {shared_size_in_bytes:>10}")
        shared_weight_inbytes+=shared_size_in_bytes
        mat.data = new_weight
        module.weight.data = torch.from_numpy(mat.toarray()).to(dev)

    # print(f"{'total':15} | {total_data:>10}")
    print(f"{'Total original weight(bytes)':15} | {original_weight_inbytes:>10} | {'after shared weight(bytes)':15} | {shared_weight_inbytes:>10}")

