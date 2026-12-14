# Training Gemma 4 to pass a surgical needle in simulation

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Best-use tracks: none
- Team lead: `@pridgenmd`
- Branch of the public fork that holds the final code: `submission-v12-3`

## What I built and why

Passing a curved surgical needle between two robotic arms is a demanding test for a general-purpose vision-language model. Gemma 4 has to read two camera views and write bounded motor commands for both instruments in a surgical training simulator (SurRoL / PyBullet). One instrument starts holding the needle. Gemma has to close the other instrument's jaws on it and release it without dropping it.

A handoff count alone is a misleading score. Two plans can both pass the needle, yet a 0.8 mm change in one move can leave the needle's point tipped back toward the instrument's shaft, so the surgeon has to regrasp before the next stitch. As a surgeon, I used Halo 1.3.0 to post-train `google/gemma-4-26B-A4B-it` in two stages. I scored both clean handoffs and a stricter "ready for the next stitch" grip standard.

1. **Imitation learning (SFT).** `17,209` examples across `1,200` simulated setups from a scripted teacher, updating both vision and language layers.
2. **Preference tuning (Halo SMPO).** `1,378` move pairs across `524` setups. Of these, `677` teach Gemma not to drop the needle, `108` correct earlier rollouts, and `593` are grip-angle pairs in which both plans pass the needle from identical camera views and differ in a single arm move.

## Results

| Main test · 12 paired setups (one H100) | Original Gemma 4 | Trained Gemma 4 |
|---|---:|---:|
| **Passed the needle cleanly** | 0/12 (0%) | **10/12 (83%)** |
| **Landed ready for the next stitch (strict score)** | 0/12 (0%) | **5/12 (42%)** |
| Issued an invalid motor command | 12/12 | 0/12 |

- All 12 attempts count toward both scores. Failed transfers and invalid commands count as zero. In `submission.yaml` the strict grip score is `surgeon_predicted_keep`, which passed 1/4, 3/4 and 1/4 across the three groups of four setups.
- Original Gemma exceeded the ±15° rotation limit on all 12 attempts, so part of the gain is learning valid command bounds.
- **12 new setups with blinded surgeon review (RTX PRO 6000).** Trained Gemma passed the needle on 8/12. Original Gemma failed command bounds on 12/12. Grading the videos before seeing automated scores, I would keep 1 grip as delivered, adjust 7, and count 4 as failed transfers. The automated check passed 2.
- **General-capability check (`surgical_transfer/general.py`).** Trained Gemma matched original Gemma at 16/16.

## How to reproduce

```bash
bash surgical_transfer/run_frozen.sh pair
```

The 12-setup paired test took `37.97` minutes on one H100 with cached weights. From an empty cache in the pinned Halo 1.3.0 Hopper container on a clean H100, `bash surgical_transfer/run_frozen.sh prepare` finished in `6.63` minutes. It installs the simulator packages, downloads Gemma 4, merges both LoRA adapters and verifies every file hash. See [`surgical_transfer/REPRODUCTION.md`](../surgical_transfer/REPRODUCTION.md) and [`surgical_transfer/ENVIRONMENT.md`](../surgical_transfer/ENVIRONMENT.md).

## What it builds on

- <https://github.com/whitecircle/halo>
- <https://huggingface.co/google/gemma-4-26B-A4B-it>
- <https://github.com/med-air/SurRoL>
- <https://github.com/WPI-AIM/ambf/tree/ambf-1.0/ambf_models/meshes/dvrk/psm>
- <https://github.com/WPI-AIM/dvrk_env/tree/master/dvrk_description/psm>
- <https://github.com/bulletphysics/bullet3>

## Limits

One instrument starts holding the needle and the simulator assists grasping once the jaws close. Because original Gemma exceeded the rotation limit on every attempt, the gain over the base model includes learning valid commands as well as learning to pass the needle. The prompt asked Gemma to end in a steady hold, so neither model completed an extra target-touch check. I helped design the task and was the only surgeon grading the 12 new videos. The general-capability check covered 16 prompts rather than a full benchmark suite. Real robots and clinical use are untested.

## Acknowledgment

- Rules read and accepted by: `@pridgenmd`, 2026-12-01
