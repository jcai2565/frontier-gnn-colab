# CS224W blog: figures and results (runs of 2026-12-09)

`figures/` holds the curated blog figures. `report/` holds the full tables (`results.md`) and every figure
`experiments/summarize.py --v2` makes. `data/` holds the per-episode result rows (slimmed), the training curves
and the held-out offline regret that the figures are drawn from.

Regenerate the curated figures from the repo root with `python scripts/cs224w/blog_figures.py` (matplotlib only).

## Captions

| Figure | Caption |
|---|---|
| `fig0_featured.png` | Featured image (16:9, 2400×1350, no text; Medium also uses it as the thumbnail). One recorded decision (the Colab's example 1): the full navigation graph (269 nodes, grey) on a partly explored floor plan, the rarefied graph G_s the GNN sees (27 nodes, blue) with its 8 frontier groups ringed, frontier cells in green, the robot's path in black, and the goal (orange star) in a room not yet seen. Suggested caption: "The robot's map as a graph: the full navigation graph (grey) and the small graph our GNN chooses on (blue). Image by the authors." |
| `fig1_headline.png` | SPL of every method on the rarefied graph G_s (filled circles) and the full nav-graph (hollow squares). The left panel is 2-D floor plans (200 episodes); the right is Habitat MP3D, zero-shot from 2-D (250 episodes). Oracle VLM scores carry noise 0.1. The student is a 35k-parameter GATv2 trained by imitation of a privileged expert with one DAgger round. |
| `fig2_noise.png` | SPL as the oracle VLM score gets noisier, on G_s. Dashed lines show each method without VLM inputs. In 2-D, the library's hand-tuned score falls below its own no-VLM baseline from noise 0.1 on, while the student stays at or above its own. In Habitat neither degrades between 0.1 and 0.3. |
| `fig3_vlm_source.png` | Habitat SPL by the source of the VLM scores, on G_s. Claude's pre-scored views beat SigLIP's for both methods. With SigLIP, the student is no better than with no VLM at all. |
| `fig4_dagger.png` | GATv2 on G_s after round 0 (expert data), after one DAgger round, and after DAgger with a 30-decisions-per-episode cap. Offline regret on 300 fresh expert episodes gets worse with DAgger, while closed-loop SPL does not (intervals overlap). The validation loss would have rejected DAgger. |
| `fig5_attention_confident.png` | One decision: 195 graph nodes become 28 on G_s with 8 frontier groups. Edge width is GATv2 attention relative to chance; dot size and label are the policy's probability per group. The policy puts 0.84 on the expert's group. Attention shows what the model reads, not what it picks. |
| `fig6_attention_uncertain.png` | A harder decision: probability is spread over five groups, and the policy's top pick (0.27) is not the expert's (0.23). The thickest attention edge leads to a group the policy gives 0.00. |
| `fig7_claude_vs_distance.png`, `fig8_siglip_vs_distance.png` | Each VLM's best-view score against the true geodesic distance to the goal, per goal category (Spearman ρ in the panel titles). |
| `fig9_episode.gif` | One illustrative 2-D episode (seed 100089, oracle VLM noise 0.1): the GATv2 student reaches the goal after 14.7 m, nearest-frontier after 49 m (shortest path 12.8 m). This seed was picked for contrast. It is not typical: over 200 floor plans the mean SPL is 0.62 vs 0.40. Re-recorded on 2026-12-10, so it is not the evaluation run of that seed (the simulator is nondeterministic). |
| `fig10_message_passing.png` | One GATv2 layer on a real G_s (the Colab's example 0): the robot's node receives a message from every branch. Arrow width is the first-layer attention of our trained GATv2 (mean over 4 heads); node colour is hop distance. The right side gives the four steps of the layer. |
| `fig11_training_loop.png` | The training pipeline: a privileged expert's recorded decisions, offline imitation with soft targets, then one DAgger round (the student drives, the expert relabels, retrain on the union). |

`fig0` and `fig9`–`fig11` come from `scripts/cs224w/record_episodes.py` (episodes; needs the simulator) and `scripts/cs224w/blog_animations.py` (rendering, from the episodes and the Colab bundle; `--featured-only` renders just `fig0`).

## Equations

`figures/equations/` holds every equation in the post as a 300-dpi PNG (white background), rendered with `python scripts/cs224w/render_equations.py` (matplotlib mathtext, no LaTeX needed; add new ones to `EQUATIONS`). eq1 SPL · eq2 message passing · eq3 GCN · eq4 GraphSAGE · eq5–6 GATv2 attention and update · eq7 expert cost · eq8 regret · eq9 soft targets · eq10 loss.

## Tables

`figures/tables/` holds the post's tables as 300-dpi PNGs (Medium has no tables), rendered with `python scripts/cs224w/render_tables.py` (add new ones to `TABLES`). tab1 decision sets · tab2 node features · tab3 parameter counts.

## Caveats to keep in the text

- **2-D episodes are not reproducible run to run.** The library's GPU graph builder is nondeterministic, and
  neither PyTorch deterministic mode nor a fixed hash seed fixes it. The same seeds give the same maps, starts and
  goals, but not the same trajectories. All comparisons are unpaired (bootstrap CIs over episodes), so treat
  gaps under about 0.04 SPL as noise.
- The oracle VLM is ground truth plus Gaussian noise: an upper bound, not a real model.
- Habitat results are on one MP3D scene (`17DRP5sb8fy`), 5 goal categories, 50 episodes each.
