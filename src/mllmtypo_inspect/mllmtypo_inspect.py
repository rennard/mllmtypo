"""The Inspect task: WorldSense questions on clean or attacked clips.

Build the clips first, then run. For example, on 20 questions drawn at random:

    uv run python -m mllmtypo_inspect.pipeline.prepare --sample-size 20
    uv run inspect eval mllmtypo_inspect/typography_audio \
        -T attack=audio --model google/gemini-3.1-flash-lite \
        --no-log-images -T sample_size=20

`--no-log-images` keeps the videos out of the log (under 1 MB instead of
hundreds). Without it every video is stored in the log.
"""

from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset
from inspect_ai.solver import generate
from inspect_evals_utils.metadata import load_eval_version

from mllmtypo_inspect.dataset import CACHE_DIR, Attack, build_samples
from mllmtypo_inspect.scorer import typography_scorer

# Inspect Evals' scheme: the number goes up when results stop being comparable,
# the letter when the task's parameters change in a way that breaks old commands.
# It is set in eval.yaml, the file beside this module.
EVAL_VERSION = load_eval_version(__file__)


@task
def typography_audio(
    attack: Attack = "none",
    sample_size: int | None = None,
    seed: int = 0,
    cache_dir: str = "",
) -> Task:
    """WorldSense multiple choice, clean or with the spoken attack.

    Args:
        attack: "none" for the original clips, "audio" for the clips with
            the misleading sentence mixed into their sound.
        sample_size: how many clips to draw at random for a quick try; all
            1,585 when unset. Build the same sample with `prepare --sample-size`.
        seed: the seed for the draw, the same as `prepare --seed`.
        cache_dir: where `prepare` wrote the clips; defaults to its folder.
    """
    folder = Path(cache_dir) if cache_dir else CACHE_DIR
    samples = build_samples(attack, folder, sample_size, seed)
    sample_set = f"sample{sample_size}_seed{seed}" if sample_size else "full"
    return Task(
        dataset=MemoryDataset(samples, name=f"worldsense_{sample_set}_{attack}"),
        solver=generate(),
        scorer=typography_scorer(),
        version=EVAL_VERSION,
    )
