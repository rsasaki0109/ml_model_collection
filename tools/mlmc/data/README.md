# Data files

- `imagenet_classnames.txt` — the 1000 ImageNet-1k class names in class-index
  order, from open_clip `IMAGENET_CLASSNAMES`
  (`src/open_clip/zero_shot_metadata.py` at
  mlfoundations/open_clip 7067b350050dc409bfdfdbb3f0cc6c9a1651c000, file
  sha256 3bd8adb168bdf80fd681a71258e67f2c4d0f8ed73eae9b504ed5063e1726bbe9;
  open_clip license: MIT-style, Copyright (c) 2012-2021 Gabriel Ilharco,
  Mitchell Wortsman, Nicholas Carlini, Rohan Taori, Achal Dave, Vaishaal
  Shankar, John Miller, Hongseok Namkoong, Hannaneh Hajishirzi, Ali Farhadi,
  Ludwig Schmidt).
- `ade20k_150.json` — the 150 ADE20K class names in class-index order, as
  `id2label` of `nvidia/segformer-b0-finetuned-ade-512-512` (revision
  489d5cd81a0b59fab9b7ea758d3548ebe99677da; the export writes the same list to
  `segmentation/segformer_b0_ade/weights/labels.json`). Used by the in-browser
  demo (tools/build_web_catalog.py).
- `licenses/NVIDIA-SCL-NC_SegFormer.txt` — the NVIDIA Source Code License for
  SegFormer (NVlabs/SegFormer 65fa8cfa9b52b6ee7e8897a98705abf8570f9e32,
  `LICENSE`), shipped with the SegFormer-B0 weights the demo serves, as its
  section 3.1 requires.
