"""Training di un MLP su FashionMNIST, con checkpoint e ripresa.

    python train.py --lr 0.01 --epochs 100 --batch-size 64 --checkpoint ckpt.pt
    python train.py --checkpoint ckpt.pt --resume
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # niente finestre: il grafico va su file
import matplotlib.pyplot as plt
import torch
from torchvision import datasets

SEED = 1991
VAL_FRACTION = 0.1
PATIENCE = 5
DATA_DIR = Path(__file__).parent / "data"


class NeuralNetwork(torch.nn.Module):
    def __init__(self, init_layer_size, last_layer_size):
        super().__init__()
        self.flatten = torch.nn.Flatten()
        self.linear_relu_stack = torch.nn.Sequential(
            torch.nn.Linear(init_layer_size, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, last_layer_size),
        )

    def forward(self, x):
        return self.linear_relu_stack(self.flatten(x))


def train(X, y, model, optimizer, loss_fn, batch_size, generator):
    model.train()
    idx = torch.randperm(len(X), generator=generator, device=X.device)  # shuffle a ogni epoca
    running = torch.zeros((), device=X.device)
    n_batches = 0

    for i in range(0, len(X), batch_size):
        b = idx[i:i + batch_size]
        loss = loss_fn(model(X[b]), y[b])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running += loss.detach()  # niente .item() qui
        n_batches += 1

    return (running / n_batches).item()


@torch.no_grad()
def test(X, y, model, loss_fn, batch_size=1024):
    model.eval()
    total_loss = torch.zeros((), device=X.device)
    correct = torch.zeros((), device=X.device)

    for i in range(0, len(X), batch_size):
        xb, yb = X[i:i + batch_size], y[i:i + batch_size]
        pred = model(xb)
        total_loss += loss_fn(pred, yb) * len(xb)
        correct += (pred.argmax(1) == yb).sum()

    return (total_loss / len(X)).item(), (correct / len(X)).item()


def load_data(train_split, device):
    ds = datasets.FashionMNIST(root=DATA_DIR, train=train_split, download=True)
    return ds.data.float().div(255).unsqueeze(1).to(device), ds.targets.to(device)


def save_plot(history, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history["train_loss"], label="train loss")
    ax[0].plot(history["val_loss"], label="val loss")
    ax[1].plot(history["val_acc"], label="val accuracy")
    for a in ax:
        a.set_xlabel("epoca")
        a.legend()
        a.grid()
    fig.savefig(path)
    plt.close(fig)


def save_atomic(obj, path):
    # scrittura su file temporaneo: un'interruzione non corrompe il checkpoint
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def best_path(checkpoint):
    return checkpoint.with_name(f"{checkpoint.stem}_best{checkpoint.suffix}")


def positive(type_):
    def parse(text):
        value = type_(text)
        if not value > 0:
            raise argparse.ArgumentTypeError(f"deve essere > 0, ricevuto {text}")
        return value
    return parse


def parse_args():
    p = argparse.ArgumentParser(description="Training FashionMNIST")
    p.add_argument("--lr", type=positive(float),
                   help="learning rate (default 0.01; con --resume, quello del checkpoint)")
    p.add_argument("--epochs", type=positive(int), default=100,
                   help="numero totale di epoche, incluse quelle già fatte (default 100)")
    p.add_argument("--batch-size", type=positive(int), default=64, help="default 64")
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoint.pt"),
                   help="file del checkpoint (default checkpoint.pt)")
    p.add_argument("--resume", action="store_true", help="riprende dal checkpoint")
    args = p.parse_args()

    if args.resume and not args.checkpoint.is_file():
        p.error(f"--resume: checkpoint non trovato: {args.checkpoint}")
    if not args.resume:
        for path in (args.checkpoint, best_path(args.checkpoint)):
            if path.exists():
                p.error(f"{path} esiste già: usa --resume o un altro --checkpoint")
    return args


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    X, y = load_data(True, device)
    X_test, y_test = load_data(False, device)

    # split train / validation, identico a ogni run perché il seed è fisso
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(SEED)).to(device)
    n_val = int(len(X) * VAL_FRACTION)
    X_val, y_val = X[perm[:n_val]], y[perm[:n_val]]
    X_tr, y_tr = X[perm[n_val:]], y[perm[n_val:]]

    model = NeuralNetwork(init_layer_size=784, last_layer_size=10).to(device)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr or 1e-2, momentum=0.9)
    shuffle_gen = torch.Generator(device=device).manual_seed(SEED)

    start_epoch, best_loss, patience_counter = 0, float("inf"), 0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    if args.resume:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if args.lr:
            for group in optimizer.param_groups:
                group["lr"] = args.lr
        if ckpt["device"] == device:  # lo stato del generatore non passa tra CPU e GPU
            shuffle_gen.set_state(ckpt["shuffle_gen"])
        start_epoch = ckpt["epoch"]
        best_loss = ckpt["best_loss"]
        patience_counter = ckpt["patience_counter"]
        history = ckpt["history"]
        print(f"ripresa dall'epoca {start_epoch}, lr {optimizer.param_groups[0]['lr']}")

    for epoch in range(start_epoch, args.epochs):
        if patience_counter >= PATIENCE:
            print(f"Early stopping dopo {epoch} epoche")
            break

        tr_loss = train(X_tr, y_tr, model, optimizer, loss_fn, args.batch_size, shuffle_gen)
        v_loss, v_acc = test(X_val, y_val, model, loss_fn)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(v_loss)
        history["val_acc"].append(v_acc)

        if v_loss < best_loss:
            best_loss, patience_counter = v_loss, 0
            save_atomic({"model": model.state_dict(), "epoch": epoch + 1, "val_loss": v_loss},
                        best_path(args.checkpoint))
        else:
            patience_counter += 1

        save_atomic({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch + 1,
            "best_loss": best_loss,
            "patience_counter": patience_counter,
            "history": history,
            "shuffle_gen": shuffle_gen.get_state(),
            "device": device,
        }, args.checkpoint)

        print(f"epoca {epoch+1}/{args.epochs}  train {tr_loss:.4f}  val {v_loss:.4f}  acc {v_acc:.3f}")

    if history["val_loss"]:
        plot_path = args.checkpoint.with_suffix(".png")
        save_plot(history, plot_path)
        print("grafico:", plot_path)

    best_file = best_path(args.checkpoint)
    if best_file.is_file():
        best = torch.load(best_file, map_location="cpu", weights_only=True)
        model.load_state_dict(best["model"])
        print(f"modello migliore: epoca {best['epoch']}, val loss {best['val_loss']:.4f}")
    else:
        print("nessun checkpoint migliore: test sull'ultimo modello")

    test_loss, test_acc = test(X_test, y_test, model, loss_fn)
    print(f"\nTEST FINALE  loss {test_loss:.4f}  acc {test_acc:.3f}")


if __name__ == "__main__":
    main()
