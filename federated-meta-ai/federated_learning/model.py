import torch
import torch.nn as nn


class FederatedModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 2)
        )

    def forward(self, x):
        return self.network(x)


def create_client_data(client_id, samples=100):

    generator = torch.Generator().manual_seed(42 + client_id)

    x = torch.randn(samples, 8, generator=generator)

    offset = client_id * 0.3

    y = ((x[:, 0] + x[:, 1] + offset) > 0).long()

    return x, y


def train_model(model, x, y, epochs=2, learning_rate=0.01):

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate
    )

    criterion = nn.CrossEntropyLoss()

    model.train()

    for _ in range(epochs):

        optimizer.zero_grad()

        output = model(x)

        loss = criterion(output, y)

        loss.backward()

        optimizer.step()

    return loss.item()


def evaluate_model(model, x, y):

    model.eval()

    with torch.no_grad():

        output = model(x)

        loss = nn.CrossEntropyLoss()(output, y)

        predictions = output.argmax(dim=1)

        accuracy = (predictions == y).float().mean()

    return loss.item(), accuracy.item()