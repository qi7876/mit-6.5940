import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import datasets, transforms

from mcunet.tinynas.elastic_nn.networks.ofa_mcunets import OFAMCUNets
from mcunet.tinynas.search.accuracy_predictor import (
    AccuracyDataset,
    MCUNetArchEncoder,
)
from mcunet.utils.arch_visualization_helper import draw_arch
from mcunet.utils.mcunet_eval_helper import calib_bn, validate
from mcunet.utils.pytorch_utils import (
    count_net_flops,
    count_parameters,
    count_peak_activation_size,
)

DATA_DIR = "data/vww-s256/val"


def build_val_data_loader(data_dir, resolution, batch_size=128, split=0):
    assert split in [0, 1]
    normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    kwargs = {"num_workers": min(8, os.cpu_count()), "pin_memory": False}

    val_transform = transforms.Compose(
        [
            transforms.Resize((resolution, resolution)),
            transforms.ToTensor(),
            normalize,
        ]
    )
    val_dataset = datasets.ImageFolder(data_dir, transform=val_transform)
    val_dataset = torch.utils.data.Subset(
        val_dataset, list(range(len(val_dataset)))[split::2]
    )
    return torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, **kwargs
    )


def load_ofa_network(checkpoint_path="vww_supernet.pth", device="cuda:0"):
    ofa_network = OFAMCUNets(
        n_classes=2,
        bn_param=(0.1, 1e-3),
        dropout_rate=0.0,
        base_stage_width="mcunet384",
        width_mult_list=[0.5, 0.75, 1.0],
        ks_list=[3, 5, 7],
        expand_ratio_list=[3, 4, 6],
        depth_list=[0, 1, 2],
        base_depth=[1, 2, 2, 2, 2],
        fuse_blk1=True,
        se_stages=[False, [False, True, True, True], True, True, True, False],
    )
    ofa_network.load_state_dict(
        torch.load(checkpoint_path, map_location="cpu")["state_dict"], strict=True
    )
    return ofa_network.to(device)


def evaluate_sub_network(
    ofa_network, cfg, image_size=None, data_dir=DATA_DIR, device="cuda:0"
):
    if "image_size" in cfg:
        image_size = cfg["image_size"]
    batch_size = 128
    ofa_network.set_active_subnet(**cfg)
    subnet = ofa_network.get_active_subnet().to(device)
    peak_memory = count_peak_activation_size(subnet, (1, 3, image_size, image_size))
    macs = count_net_flops(subnet, (1, 3, image_size, image_size))
    params = count_parameters(subnet)
    calib_bn(subnet, data_dir, batch_size, image_size)
    val_loader = build_val_data_loader(data_dir, image_size, batch_size)
    acc = validate(subnet, val_loader)
    return acc, peak_memory, macs, params


def visualize_subnet(cfg):
    draw_arch(cfg["ks"], cfg["e"], cfg["d"], cfg["image_size"], out_name="viz/subnet")
    im = Image.open("viz/subnet.png")
    im = im.rotate(90, expand=1)
    plt.figure(figsize=(im.size[0] / 250, im.size[1] / 250))
    plt.axis("off")
    plt.imshow(im)
    plt.show()


def build_arch_encoder(ofa_network, image_size_list=None):
    if image_size_list is None:
        image_size_list = [96, 112, 128, 144, 160]
    return MCUNetArchEncoder(
        image_size_list=image_size_list,
        base_depth=ofa_network.base_depth,
        depth_list=ofa_network.depth_list,
        expand_list=ofa_network.expand_ratio_list,
        width_mult_list=ofa_network.width_mult_list,
    )
