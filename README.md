# Experiment4 — Sensory, workspace and motor loops

Edit: Astra 6.3 fixed some shortcuts chat insta had taken. 

Two embodied explorers share a persistent gallery, see pictures and each other, move, think privately, speak and optionally create paintings. They share one frozen Qwen3-1.7B model but maintain separate runtime histories, goals, fatigue and intentions.

Experiment4 extends [Experiment3](https://github.com/anttiluode/Experiment3) by separating sensory entry, workspace processing and motor selection, inspired by Figure 2 of [Gurnee et al., J-space study](https://arxiv.org/abs/2607.15495) and the [Platonic Representation Hypothesis in Jacobian-Space](https://arxiv.org/abs/2611.33304).

## Architecture

```mermaid
flowchart TD
    W[Shared gallery] --> E[DeiT visual encoder]
    E --> N[Novelty and prediction error]
    N -->|Selective injection| S[Qwen early sensory layer 4]
    S --> J[Workspace layer 15]
    J --> D[Private thought and executive vote]
    D --> M[Motor outcome selection]
    E --> M
    M --> W
    D --> P[Speech or SDXL painting]
    P --> W
    C[Collision reflex] --> M
```

The paper describes sensory, workspace and motor regimes within a transformer. Here we extend that distinction experimentally to a recurrent embodied system. The paper's motor regime concerns token output, not physical movement; our external motor controller is an engineered extension.

### What changed from Experiment3

- **Sensory:** fit a new reduced-rank orthogonal bridge from DeiT class gradients to early Qwen logit gradients. The default injection layer is 4, instead of the previous layer-9 later-channel rotation.
- **Selective entry:** compare the current visual state with the predicted next view and last attended view. A novelty threshold gates visual injection. Routine frames need not continually steer private thought.
- **Workspace:** retain the existing layer-15 LilBuddy lens pack and separate private histories. Read out the five closest shared anchor directions as diagnostic concepts.
- **Executive:** continuation-likelihood votes select stay, roam, approach, speak, paint or repaint, subject to availability and a running baseline. The sensory push can affect the vote directly.
- **Motor:** evaluate candidate visual outcomes in workspace coordinates against the current thought gist, with visual fatigue. Explicit approach, collision avoidance and empty-space exploration remain engineered skills.
- **Feedback:** the selected candidate view becomes the next expected sensory state. Unexpected changes can reopen the sensory gate.

## Installation

Python with PyTorch and a CUDA-capable GPU is recommended. The project reuses the Hugging Face model cache from earlier experiments.

```powershell
git clone https://github.com/anttiluode/Experiment4
cd Experiment4
python3.13 -m pip install -r requirements.txt
python3.13 -m pip install diffusers accelerate safetensors
```

Put at least four JPG, PNG or WebP object photographs in a directory named `photos`. For the first run, leave the optional image generator unloaded:

```powershell
python3.13 live.py --no-paint
```

Open http://127.0.0.1:7861 in your browser.

For the full gallery with SDXL-Turbo painting:

```powershell
python3.13 live.py
```

Initial calibration fits the visual bridges and a small action-conditioned forward predictor. The default motor lookahead uses actual rendered candidate views rather than relying on that predictor. Model downloads and calibration can take time.

## Parameters

| Option | Default | Purpose |
|---|---|---|
| `--sensory-layer` | 4 | Qwen block used for early visual injection |
| `--novelty` | 0.12 | Relative visual novelty threshold |
| `--eye_gain` | 0.12 | Visual steering strength |
| `--seed` | 0 | Random seed |
| `--samples` | 480 | Motor babbling transitions |
| `--photos` | photos | Initial gallery images |
| `--world` | world | Persistent paintings and positions |
| `--no-paint` | off | Disable SDXL |
| `--paint_cooldown` | 60 | Seconds between automatic painting opportunities per explorer |
| `--port` | 7861 | Local HTTP port |

## Controls and observations

The existing two-explorer interface supports nudges, action requests, pause, automatic speech and painting controls.

- **Real:** fitted visual bridges.
- **Shuffled:** mismatched anchor controls.
- **Blind:** no visual injection or workspace-directed visual motor score; explicit spatial skills remain available.
- **Zero:** no movement or visual injection; not a complete shutdown of internal computation.

Inspect `live_log.jsonl` or the local `/state` endpoint for novelty, gate state, concept readouts, action votes, motor scores and trajectories. The inherited HTML interface does not yet have dedicated panels for all new diagnostics. Paintings and their positions persist in the world directory.

## Research questions

1. Can an explorer move routinely while its workspace remains occupied by an unrelated thought?
2. Does an unexpected visual event change the workspace readout and subsequent action?
3. Does early sensory injection outperform shuffled alignment or blind operation?
4. Can a thought select a movement whose sensory consequence matches that thought?

A useful first comparison is real versus shuffled versus blind, using identical starting photos, seeds and fresh world directories. Log gate events, concept changes and action changes. Compare against a no-injection baseline and inspect whether explicit spatial skills explain the behavior. These are proposed tests, not established results.

## Limitations and status

- Experiment4 has been committed but has not yet been runtime-tested.
- The early lens uses three short contexts and final-token logit gradients, not the full paper's averaged Jacobian methodology. Only labels that encode as one space-prefixed Qwen token are used.
- Layer 4 and the novelty threshold are experimental defaults, not measured optimal choices.
- The novelty gate is external code, not a discovered native attention mechanism. Injection affects all token positions during a gated forward pass.
- Exact lookahead uses the renderer; it is not evidence of learned motor prediction. The inherited learned-lookahead option is not a validated alternative.
- Text context still supplies explicit relative position and visibility of the other explorer, including information unavailable from pixels alone. Blind mode is therefore not total sensory deprivation.
- The layer-15 gist and anchor readout are proxies for workspace content, not proof of consciousness.
- SDXL conditioning alignment is experimental, not a validated diffusion Jacobian lens. GPU memory use and first-generation behavior remain to be tested.

## Testing the connections

Run from the repository root with the usual photos installed. Use a fresh world directory for each comparison.

```powershell
python3.13 live.py --world audit --no-radar --paint-pairs
```

- By default the prompt includes the partner's distance, bearing and pixel visibility. `--no-radar` removes those readings and automatic approach. Both agents still get their last movement and nearby speech. Manual approach, collision checks and proximity-based hearing still use geometry. The map is for the human observer.
- Auto paint makes painting eligible after cooldown. The vote with the largest log-odds lift above 0.35 wins unless manually overridden. Successful paintings in `audit/paint.jsonl` record the source, seed, thought and votes. With pairs enabled, each success costs an additional generation. Compare `audit/pairs/` images made with identical gist and seed under real and shuffled conditioning. Only the selected image enters the world. Judge concept matches blind across multiple pairs. Different pixels alone establish little.
- The display shows current visibility after movement. Check `before` in `live_log.jsonl` for the decision-time reading. Thought associations come from Qwen and can reflect recent dialogue. A speech candidate can be dropped as a duplicate.

### Can a photograph change the right word?

Put independent photos outside the gallery in a folder named `probe_photos`. Name files by ImageNet label with an optional underscore suffix, e.g. `guitar_01.jpg`. Run with an empty folder first to list supported labels. Use several classes and several different images per class.

```powershell
python3.13 live.py --probe probe_photos --world test1 --seed 1
```

The probe excludes these label names from both bridge fits. It forces a single visual injection relative to the room mean under a fixed prompt. It saves changes from the no-injection logits to `test1/probe.json` and exits before loading SDXL. For each label, compare its logit change on matching images with its change on all other images. The reported score averages these differences across labels. Look for positive real scores consistently above shuffled across seeds and new photos. This tests immediate word evidence only. Related labels can remain in training, and free speech and navigation require separate tests.

## Related projects

[Experiment3](https://github.com/anttiluode/Experiment3) · [Experiment2](https://github.com/anttiluode/Experiment2) · [LilBuddy6](https://github.com/anttiluode/LilBuddy6) · [PlatonicSense](https://github.com/anttiluode/PlatonicSense) · [MathematicalQualiaClaude2](https://github.com/anttiluode/MathematicalQualiaClaude2)

MIT license.
