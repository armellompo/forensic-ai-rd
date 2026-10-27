"""PSCC-Net, a pre-trained detector of edited regions (splicing, copy-move, removal).

Liu, Liu, Chen, Wang and Ma, "PSCC-Net: Progressive Spatio-Channel
Correlation Network for Image Manipulation Detection and Localization",
IEEE Transactions on Circuits and Systems for Video Technology, 2022.

The network code in networks.py is adapted from the authors' repository,
https://github.com/proteus1991/PSCC-Net (MIT License, Copyright (c) 2022
Xiaohong Liu; see LICENSE in this folder). Its HRNet backbone is by
Microsoft (MIT License). Changes: configuration as plain dictionaries
instead of yacs, an unused line that fails on current NumPy removed, and
no ImageNet starting weights loaded (the trained weights replace them).

The released weights were trained on the authors' synthetic dataset
(about 380,000 images built from COCO, KCMI, VISION and Dresden photos),
not on CASIA, so CASIA v2 is an unseen test for them.
"""
