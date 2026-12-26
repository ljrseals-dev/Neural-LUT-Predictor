"""Small deterministic training helper for the synthetic research objective."""
import numpy as np


def train_synthetic(images, epochs=1, batch_size=2, learning_rate=1e-3, seed=0, device="cpu"):
    try:
        import torch
        from torch.utils.data import DataLoader, Subset
    except ImportError as error:
        raise RuntimeError("install lut-predictor[neural]") from error
    from .neural import build_model
    from .neural_dataset import SyntheticLUTDataset
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size, and learning_rate must be positive")
    torch.manual_seed(seed)
    dataset = SyntheticLUTDataset(images, length=max(epochs * batch_size * 2, 10), seed=seed)
    split = max(1, int(len(dataset) * 0.8))
    train_data = Subset(dataset, range(split))
    validation_data = Subset(dataset, range(split, len(dataset)))
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=generator)
    validation_loader = DataLoader(validation_data, batch_size=batch_size, shuffle=False)
    model = build_model(17).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for reference, target, expected in train_loader:
            reference = reference.permute(0, 3, 1, 2).to(device)
            target = target.permute(0, 3, 1, 2).to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(reference, target)
            loss = torch.nn.functional.l1_loss(prediction, expected.to(device))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        validation_losses = []
        with torch.no_grad():
            for reference, target, expected in validation_loader:
                prediction = model(reference.permute(0, 3, 1, 2).to(device),
                                   target.permute(0, 3, 1, 2).to(device))
                validation_losses.append(float(torch.nn.functional.l1_loss(
                    prediction, expected.to(device)).cpu()))
        history.append({"epoch": epoch + 1, "train_l1": float(np.mean(losses)),
                        "validation_l1": float(np.mean(validation_losses))})
    return model, history
