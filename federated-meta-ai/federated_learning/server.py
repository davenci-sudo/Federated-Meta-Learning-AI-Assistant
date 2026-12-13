from pathlib import Path

import torch

from flwr.app import ArrayRecord, ConfigRecord, Context

from flwr.server import ServerApp

from flwr.serverapp.strategy import FedAvg

from federated_learning.model import FederatedModel


app = ServerApp()


@app.main()
def main(grid, context: Context):

    print("\nFEDERATED LEARNING SERVER STARTED")

    num_rounds = context.run_config["num-server-rounds"]

    learning_rate = context.run_config["learning-rate"]

    model = FederatedModel()

    initial_arrays = ArrayRecord(model.state_dict())

    strategy = FedAvg(
        fraction_train=1.0,
        fraction_evaluate=1.0
    )

    result = strategy.start(
        grid=grid,
        initial_arrays=initial_arrays,
        train_config=ConfigRecord({
            "lr": learning_rate
        }),
        num_rounds=num_rounds
    )

    root = Path(__file__).resolve().parents[1]

    model_path = root / "models" / "federated_global_model.pt"

    model_path.parent.mkdir(exist_ok=True)

    torch.save(
        result.arrays.to_torch_state_dict(),
        model_path
    )

    print("\nFEDERATED LEARNING COMPLETED")

    print("Global model saved:", model_path)