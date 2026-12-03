# Datasets

OCID is the training and in-dataset evaluation set. YCB-Video is used only for cross-dataset
evaluation, and only after a model has been selected on the OCID validation split.

## OCID

Object Clutter Indoor Dataset, TU Wien. Record [10.48436/pcbjd-4wa12](https://doi.org/10.48436/pcbjd-4wa12),
license CC BY 4.0. Cite Suchi, Patten, Fischinger and Vincze, *EasyLabel: A Semi-Automatic
Pixel-wise Object Annotation Tool for Creating Robotic RGB-D Datasets*, ICRA 2019.

Downloaded `OCID-dataset.tar.gz` (6,822,716,319 bytes, MD5 `aa0eff01f75104c40e4243e6f892a757`,
checksum verified) and extracted to `OCID_ROOT`.

What is actually on disk (inspected 2026-11-19, `results/reports/ocid_inspection.json`):

| item | value |
|---|---|
| frames | 2390 (the paper reports 2346) |
| sequences | 178, in 89 scene groups |
| subsets | ARID10 820, ARID20 1066, YCB10 504 frames |
| locations | floor 1140, table 1250 |
| cameras | bottom and top, 1195 frames each; every scene group has both |
| sequence length | 10, 11, 20 or 21 frames |
| image size | 640×480 |
| RGB | 8-bit PNG |
| depth | 16-bit PNG, millimetres, 0 = invalid (about 10–13% of pixels) |
| label | 16-bit PNG, one integer per pixel |
| point cloud | organised binary PCD, fields `x y z rgba label`, metres, pixel-aligned with the PNGs |

The cloud's `z` matches the depth PNG to within 1 mm (the millimetre quantisation), and its `rgba`
matches the RGB PNG exactly. Its `label` channel does **not** match the label PNG: it is shifted
down by one, with the invalid pixels stored under a high id. All instance masks in this project
come from the label PNG. The cloud is used only for its XYZ, indexed by that mask.

Label convention, checked on the first frame of all 178 sequences and on the images in
`results/figures/ocid_inspection/label_convention.png`:

- `0` is invalid (the depth holes and the image border).
- On a **table**, `1` is the surround (wall or floor around the table) and `2` is the table plane. Objects are `3` upward.
- On the **floor**, `1` is the floor plane. `2` upward are objects. Most floor sequences already contain one object in the first frame, so the frame index is not the object count.
- `ARID10/floor/top/curved/seq05` stores the same ids plus 255 (`256` = floor, `257` = first object). `normalize_label` subtracts 255. No other sequence has a label above 255.
- `ARID10/floor/bottom/fruits/seq37` (10 frames) has no point clouds. Those frames still have depth, so a 3D estimate is produced, but there is no cloud to compare it with.

The label images are instance ids. They do not contain object names, colours or categories.
Category questions are not generated.

### Splits

`data/metadata/ocid_splits.json`, seed 42. The split unit is the scene group
(`subset/location/[category]/sequence`). Both cameras of a group stay together, and the groups
are shuffled inside each `subset/location` stratum. Fractions 0.70 / 0.15 / 0.15, with at least
one group in val and in test for every stratum.

| split | scene groups | frames with objects | instances |
|---|---|---|---|
| train | 61 | 1580 | 12287 |
| val | 14 | 360 | 2780 |
| test | 14 | 360 | 2780 |

Frames whose label contains only the support plane are dropped. `prepare_dataset.py` refuses to
overwrite this file if a recomputation differs.

### Intrinsics

OCID publishes none. They are fitted, on train-split clouds only, by least squares:
`u = fx X/Z + cx`, `v = fy Y/Z + cy`. Median over 20 frames per camera
(`data/metadata/ocid_intrinsics.json`):

| camera | fx | fy | cx | cy | worst RMS | largest frame-to-frame spread |
|---|---|---|---|---|---|---|
| bottom | 570.343 | 570.341 | 319.501 | 239.500 | 0.30 px | 0.04 px |
| top | 570.344 | 570.340 | 319.500 | 239.500 | 0.26 px | 0.06 px |

RMS is the root-mean-square over the sampled pixels. The worst single pixel in those fits is 10.4 px off, so the pinhole model does not describe every pixel. Frame-to-frame spread of the fitted parameters is under 0.07 px.

The two cameras have essentially the same intrinsics; they differ in where they are mounted, which
this project does not estimate. Positions are in the camera frame (x right, y down, z forward,
metres). There is no camera-to-robot calibration, so no robot-frame position is produced.

## YCB-Video

BOP version of YCB-Video (Xiang et al., RSS 2018), MIT license.
Only `ycbv_base.zip` and `ycbv_test_bop19.zip` are downloaded (about 660 MB). The full real
training set is about 70 GB and is not used.

`test_targets_bop19.json` lists 900 images from 12 test videos (the file has 4123 rows because
each row is one object instance). Each image has RGB, a depth PNG, per-instance visible masks,
`cam_K` and a 6D pose. Depth scale and intrinsics come from `scene_camera.json` and differ per
video; nothing is fitted or assumed.

All 12 videos are a cross-dataset **test** split. None of them is used for training or for
choosing a checkpoint. The visible masks are oracle proposals, same as on OCID. They overlap on
some pixels; those pixels are left unlabelled instead of being given to either instance. The pose
translation `cam_t_m2c` is the object model's origin, which BOP placed at the centre of the
model's bounding box, so it lies inside the object rather than on the visible surface. A
surface estimate from depth is therefore not directly comparable to it, and the comparison is
reported with that bias stated.

Object ids are YCB category numbers. Questions stay instance-based (count, relative position,
selection) so no category mapping between OCID and YCB-Video is required.
