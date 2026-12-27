"""Chequeos de los experimentos: clasificador, partición de datos e inpainting."""
import numpy as np
import torch

from scripts.classify import FolderDataset, PretrainedResNet, split_real
from ddpm.diffusion import GaussianDiffusion
from scripts.inpaint import inpaint, make_mask


def test_resnet_upsamples_32x32_to_10_classes():
    model=PretrainedResNet(size=64, weights=None).eval()
    assert model(torch.randn(2, 3, 32, 32)).shape==(2, 10)


def test_split_real_is_balanced_disjoint_and_val_is_fixed():
    targets=np.repeat(np.arange(10), 600)
    tr, val=split_real(targets, 50, 100, seed=0)
    tr2, val2=split_real(targets, 10, 100, seed=1)
    assert len(tr)==500 and len(val)==1000
    assert np.bincount(targets[tr]).tolist()==[50]*10
    assert not set(tr)&set(val) and not set(tr2)&set(val)
    assert np.array_equal(val, val2)


def test_folder_dataset_labels_follow_index(tmp_path):
    from PIL import Image
    for i in range(12):
        Image.new("RGB", (32, 32)).save(tmp_path/f"{i:05d}.png")
    ds=FolderDataset(str(tmp_path), lambda im: im)
    assert [ds[i][1] for i in range(12)]==[i%10 for i in range(12)]


def test_inpaint_keeps_known_region():
    d=GaussianDiffusion(20, "linear")
    x0=torch.rand(2, 3, 32, 32)*2-1
    mask=make_mask("center")
    x=inpaint(lambda x, t: torch.zeros_like(x), d, x0, mask)
    torch.testing.assert_close(x*mask, x0*mask)
    assert make_mask("center")[0, 0].mean()==0.75 and make_mask("right")[0, 0].mean()==0.5
