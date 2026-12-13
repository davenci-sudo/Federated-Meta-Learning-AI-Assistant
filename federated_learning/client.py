import torch

from flwr.app import (
    ArrayRecord,
    Context,
    Message,
    MetricRecord,
    RecordDict
)

from flwr.client import ClientApp

from federated_learning.model import (
    FederatedModel,
    create_client_data,
    train_model,
    evaluate_model
)


app = ClientApp()


@app.train()
def train(msg: Message, context: Context):

    client_id = int(context.node_config["partition-id"])

    model = FederatedModel()

    model.load_state_dict(
        msg.content["arrays"].to_torch_state_dict()
    )

    x, y = create_client_data(client_id)

    learning_rate = float(msg.content["config"]["lr"])

    loss = train_model(
        model,
        x,
        y,
        epochs=2,
        learning_rate=learning_rate
    )

    print(f"Client {client_id} training completed")

    content = RecordDict({

        "arrays": ArrayRecord(model.state_dict()),

        "metrics": MetricRecord({
            "train_loss": float(loss),
            "num-examples": len(x)
        })

    })

    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):

    client_id = int(context.node_config["partition-id"])

    model = FederatedModel()

    model.load_state_dict(
        msg.content["arrays"].to_torch_state_dict()
    )

    x, y = create_client_data(client_id)

    loss, accuracy = evaluate_model(model, x, y)

    content = RecordDict({

        "metrics": MetricRecord({
            "eval_loss": float(loss),
            "eval_accuracy": float(accuracy),
            "num-examples": len(x)
        })

    })

    return Message(content=content, reply_to=msg)