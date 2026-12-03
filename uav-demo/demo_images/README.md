Demo images and their ground-truth labels go here.

  demo_images/heridal/   vegetation - "all models do the basic job"
  demo_images/urban/     NITC       - "ours beats the baseline"
  demo_images/marine/    SeaDronesSee - "ours beats the baseline"

Two ways to fill it:
  * scripts/pick_demo_images.py copies the best test images AND their label files here
    (the label has the same name as the image, so the demo finds it automatically);
  * or copy unzipped test folders as they are (e.g. heridal/images + heridal/labels).

The demo indexes every  <name>.txt  under this folder (recursively): upload  <name>.jpg
in the page and per-image metrics appear. Use images from the TEST split only.
