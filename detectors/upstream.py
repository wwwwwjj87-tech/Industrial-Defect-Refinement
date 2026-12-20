from __future__ import annotations
import torch, numpy as np, torchvision.models as tv_models, sys, types
import torch.nn.functional as F

# PatchCore constructs an unused FAISS default at import. All searches use TorchExactNN.
if "faiss" not in sys.modules:
    stub = types.ModuleType("faiss")
    stub.omp_set_num_threads = lambda *x: None
    sys.modules["faiss"] = stub
from patchcore import patchcore as pc_model, sampler as pc_sampler

SEED = 43
CORESET_PCT = 0.01


class TorchExactNN:
    """Drop-in replacement for patchcore.common.FaissNN using exact PyTorch CUDA L2 search."""

    def __init__(self, device: torch.device, chunk_size: int = 1024):
        self.device = device
        self.chunk_size = chunk_size
        self.index_t: torch.Tensor | None = None

    def fit(self, features: np.ndarray) -> None:
        self.index_t = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32)).to(
            self.device
        )

    def run(
        self,
        n_nearest_neighbours: int,
        query_features: np.ndarray,
        index_features: np.ndarray | None = None,
    ):
        idx_t = (
            self.index_t
            if index_features is None
            else torch.from_numpy(np.ascontiguousarray(index_features, dtype=np.float32)).to(
                self.device
            )
        )
        assert idx_t is not None
        q_np = np.ascontiguousarray(query_features, dtype=np.float32)
        n_q = q_np.shape[0]
        dists_out = np.empty((n_q, n_nearest_neighbours), dtype=np.float32)
        inds_out = np.empty((n_q, n_nearest_neighbours), dtype=np.int64)
        for st in range(0, n_q, self.chunk_size):
            ed = min(st + self.chunk_size, n_q)
            q_t = torch.from_numpy(q_np[st:ed]).to(self.device)
            # Squared L2 distance matching faiss.IndexFlatL2
            d = torch.cdist(q_t, idx_t, p=2.0).pow_(2)
            if n_nearest_neighbours == 1:
                vals, idxs = d.min(dim=1, keepdim=True)
            else:
                vals, idxs = torch.topk(d, k=n_nearest_neighbours, dim=1, largest=False)
            dists_out[st:ed] = vals.cpu().numpy()
            inds_out[st:ed] = idxs.cpu().numpy()
        return dists_out, inds_out

    def reset_index(self):
        self.index_t = None


def build_patchcore(
    input_shape: tuple[int, int, int], device: torch.device, seed: int = SEED
) -> pc_model.PatchCore:
    torch.manual_seed(seed)
    np.random.seed(seed)
    backbone = tv_models.wide_resnet50_2(weights="IMAGENET1K_V1")
    backbone.name = "wideresnet50"
    nn_method = TorchExactNN(device=device)
    sampler = pc_sampler.ApproximateGreedyCoresetSampler(
        percentage=CORESET_PCT,
        device=device,
        number_of_starting_points=10,
        dimension_to_project_features_to=128,
    )
    pc = pc_model.PatchCore(device=device)
    pc.load(
        backbone=backbone,
        layers_to_extract_from=["layer2", "layer3"],
        device=device,
        input_shape=input_shape,
        pretrain_embed_dimension=1024,
        target_embed_dimension=1024,
        patchsize=3,
        patchstride=1,
        anomaly_score_num_nn=1,
        featuresampler=sampler,
        nn_method=nn_method,
    )
    return pc


@torch.no_grad()
def predict_raw_maps_and_scores(
    pc: pc_model.PatchCore,
    imgs_tensor: torch.Tensor,
    valid_masks: np.ndarray,
    batch_size: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Run PatchCore inference, returning raw spatial maps (N, H, W) and valid-region max image scores (N,)."""
    n, _, h, w = imgs_tensor.shape
    raw_maps = np.zeros((n, h, w), dtype=np.float32)
    img_scores = np.zeros((n,), dtype=np.float64)
    for st in range(0, n, batch_size):
        ed = min(st + batch_size, n)
        _, masks = pc._predict(imgs_tensor[st:ed])
        for k, m in enumerate(masks):
            idx = st + k
            m32 = np.asarray(m, dtype=np.float32)
            raw_maps[idx] = m32
            vm = valid_masks[idx] > 0
            img_scores[idx] = float(m32[vm].max()) if vm.any() else float(m32.max())
    return raw_maps, img_scores
