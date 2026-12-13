
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meta_learning.preference_model import PreferenceMLP
from meta_learning.maml import MAML


MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

DEVICE = "cpu"

PREFERENCE_FEATURES = [
    "concise",
    "detailed",
    "examples",
    "formal",
    "friendly",
    "technical",
    "step_by_step",
    "bullet_points",
]


def generate_preference_tasks(
    number_of_users=30,
    support_size=32,
    query_size=32,
    seed=42,
):
    generator = torch.Generator().manual_seed(seed)
    tasks = []

    for _ in range(number_of_users):

        user_weights = torch.randn(
            len(PREFERENCE_FEATURES),
            generator=generator,
        )

        support_x = torch.randint(
            0, 2,
            (support_size, 8),
            generator=generator,
        ).float()

        query_x = torch.randint(
            0, 2,
            (query_size, 8),
            generator=generator,
        ).float()

        support_y = (
            support_x @ user_weights > 0
        ).float()

        query_y = (
            query_x @ user_weights > 0
        ).float()

        tasks.append(
            (support_x, support_y, query_x, query_y)
        )

    return tasks


def main():
    torch.manual_seed(42)

    print("MAML Preference Training Started")
    print("Device:", DEVICE)
    print("Features:", PREFERENCE_FEATURES)

    model = PreferenceMLP(
        input_size=8,
        hidden_size=32,
    )

    maml = MAML(
        model=model,
        learning_rate=0.01,
        meta_learning_rate=0.001,
        inner_steps=2,
        device=DEVICE,
    )

    tasks = generate_preference_tasks(
        number_of_users=30,
        support_size=32,
        query_size=32,
    )

    maml.meta_train(
        tasks,
        epochs=100,
    )

    save_path = MODEL_DIR / "preference_maml.pt"
    maml.save(save_path)

    print("\nMAML Training Completed!")
    print("Model saved:", save_path)


if __name__ == "__main__":
    main()