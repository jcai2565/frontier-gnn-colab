# CS224W Colab: frontier exploration with GNNs

`frontier_gnn.ipynb` is the public, self-contained notebook for the blog post. It does not import this
(private) repository: the model and data code are inlined, and all data comes from one zip bundle
downloaded at the top of the notebook (`BUNDLE_URL`).

* Regenerate the notebook: `python scripts/cs224w/make_colab.py` (also writes `frontier_gnn_test.py`,
  the code cells as a plain script).
* Rebuild the bundle (on the GPU machine, needs the library): `python scripts/cs224w/export_colab_bundle.py`,
  then copy `docs/cs224w/data/*.jsonl` and `offline_heldout.json` into `bundle/results/` and zip the
  `bundle/` folder.
* Test end to end: `BUNDLE_DIR=/path/to/bundle python frontier_gnn_test.py`.

Bundle contents (~75 MB): `decisions/{round0,round1,heldout}/epNNNNN.npz` (recorded G_s decisions),
`checkpoints/*_gs_r*.pt` (state dict + config, no paths), `examples/ex{0..3}.npz` + `frames.npz`
(map snapshots for the figures), `results/*.jsonl` (closed-loop episode rows).
